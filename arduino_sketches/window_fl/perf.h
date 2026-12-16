/*
 * perf.h - timing and memory helpers for window_fl.ino
 *
 * Timing uses the DWT cycle counter (64 MHz, so ~16 ns resolution). On the
 * PC simulator there is no DWT, so we fall back to micros().
 *
 * Memory numbers come from Mbed OS's built-in heap/stack stats, which the
 * Nano 33 BLE core already has enabled. perfStackDepth() measures how much
 * stack a single call uses: fill the free stack with a known pattern, run the
 * call, then look for the deepest word that changed. Interrupts share the
 * same stack, so expect up to ~200 bytes of noise.
 */
#ifndef WAD_PERF_H
#define WAD_PERF_H

#include <stdint.h>

#if defined(ARDUINO_ARCH_MBED) && defined(__arm__)
#define WAD_ON_MBED 1
#include <cmsis_os2.h>
#include <mbed_stats.h>
#include <rtx_os.h>
#else
#define WAD_ON_MBED 0
#endif

static constexpr uint32_t kCpuHz = 64000000u; // nRF52840 core clock
static constexpr float kCyclesPerUs = kCpuHz / 1e6f;

// ------------------------------ cycle counter -------------------------------
#if WAD_ON_MBED
#define WAD_DEMCR (*(volatile uint32_t *)0xE000EDFCu)     /* CoreDebug->DEMCR */
#define WAD_DWT_CTRL (*(volatile uint32_t *)0xE0001000u)  /* DWT->CTRL        */
#define WAD_DWT_CYCCNT (*(volatile uint32_t *)0xE0001004u) /* DWT->CYCCNT      */
#endif

static bool perfDwt = false; // set once the cycle counter is running

static void perfInit()
{
#if WAD_ON_MBED
  WAD_DEMCR |= (1u << 24); /* TRCENA: enable the DWT block    */
  WAD_DWT_CYCCNT = 0;
  WAD_DWT_CTRL |= 1u;      /* CYCCNTENA: start the counter    */
  uint32_t a = WAD_DWT_CYCCNT;
  for (volatile int i = 0; i < 100; i++) {}
  perfDwt = WAD_DWT_CYCCNT != a;
#endif
}

// wraps every ~67 s, but differences are still fine
static inline uint32_t perfCycles()
{
#if WAD_ON_MBED
  if (perfDwt) return WAD_DWT_CYCCNT;
#endif
  return micros() * (kCpuHz / 1000000u);
}

// min / mean / max over repeated runs
struct PerfStat {
  uint32_t n = 0, minC = 0xFFFFFFFFu, maxC = 0;
  uint64_t sumC = 0;
  void add(uint32_t c)
  {
    n++;
    sumC += c;
    if (c < minC) minC = c;
    if (c > maxC) maxC = c;
  }
  float minUs() const { return n ? minC / kCyclesPerUs : 0.0f; }
  float maxUs() const { return n ? maxC / kCyclesPerUs : 0.0f; }
  float meanCycles() const { return n ? (float)((double)sumC / n) : 0.0f; }
  float meanUs() const { return meanCycles() / kCyclesPerUs; }
};

// ------------------------------ memory: Mbed stats --------------------------
struct PerfMem {
  bool ok = false;               // false when Mbed stats aren't available
  uint32_t heapCur = 0, heapMax = 0, heapReserved = 0;
  uint32_t mainStackMax = 0, mainStackReserved = 0; // the loop() thread
  uint32_t allStackMax = 0, allStackReserved = 0;   // all threads together
  uint32_t threads = 0;
};

static PerfMem perfMemory()
{
  PerfMem m;
#if WAD_ON_MBED
  mbed_stats_heap_t h;
  mbed_stats_heap_get(&h);
  m.heapCur = h.current_size;
  m.heapMax = h.max_size;
  m.heapReserved = h.reserved_size;

  mbed_stats_stack_t all;
  mbed_stats_stack_get(&all);
  m.allStackMax = all.max_size;
  m.allStackReserved = all.reserved_size;

  mbed_stats_stack_t each[16];
  size_t cnt = mbed_stats_stack_get_each(each, 16);
  m.threads = (uint32_t)cnt;
  uint32_t me = (uint32_t)osThreadGetId();
  for (size_t i = 0; i < cnt; i++) {
    if (each[i].thread_id == me) {
      m.mainStackMax = each[i].max_size;
      m.mainStackReserved = each[i].reserved_size;
    }
  }
  m.ok = m.heapReserved > 0 || m.allStackReserved > 0;
#endif
  return m;
}

// ------------------------------ memory: stack probe -------------------------
static constexpr uint32_t kProbeGap = 64; // leave some room below our own frame

#if WAD_ON_MBED
static inline uintptr_t perfSp()
{
  uintptr_t sp;
  __asm volatile("mov %0, sp" : "=r"(sp));
  return sp;
}
#endif

// Peak stack (bytes) used by one call of fn(). Returns -1 if we can't
// measure it here (fn still runs).
template <typename F>
__attribute__((noinline)) static int32_t perfStackDepth(F &&fn)
{
#if WAD_ON_MBED
  osThreadId_t id = osThreadGetId();
  osRtxThread_t *t = (osRtxThread_t *)id;
  uint32_t space = id ? osThreadGetStackSpace(id) : 0; // 0 if no watermark
  uintptr_t sp = perfSp();
  uintptr_t bottom = t && t->stack_mem ? (uintptr_t)t->stack_mem : 0;
  uintptr_t mark = bottom + space;   // RTX high-water mark
  uintptr_t top = (sp - kProbeGap) & ~(uintptr_t)3;
  if (!bottom || space < 8 || sp < bottom || sp > bottom + t->stack_size || mark + 4 >= top) {
    fn();
    return -1;
  }
  // below `mark` is still untouched fill; paint the rest, but leave the word
  // at `mark` alone so RTX's own watermark keeps working
  for (volatile uint32_t *w = (volatile uint32_t *)(mark + 4); (uintptr_t)w < top; w++)
    *w = osRtxStackFillPattern;

  fn();

  // find the deepest word fn() wrote to
  const volatile uint32_t *p = (const volatile uint32_t *)(bottom + 4);
  while ((uintptr_t)p < mark && *p == osRtxStackFillPattern) p++;
  if ((uintptr_t)p >= mark) {
    p = (const volatile uint32_t *)(mark + 4);
    while ((uintptr_t)p < top && *p == osRtxStackFillPattern) p++;
  }
  return (int32_t)(sp - (uintptr_t)p);
#else
  fn();
  return -1;
#endif
}

// ------------------------------ benchmark runner ----------------------------
// Lives here and not in the .ino because the Arduino IDE breaks templates there.
// Output: BENCH,name,n,min_us,mean_us,max_us,mean_cycles,micros_mean_us,stack_bytes
// (micros_mean_us is a sanity check on the cycle counter)
static void printBench(const char *name, const PerfStat &st, float microsMeanUs, int32_t stackBytes)
{
  Serial.print("BENCH,"); Serial.print(name); Serial.print(','); Serial.print(st.n); Serial.print(',');
  Serial.print(st.minUs(), 2); Serial.print(','); Serial.print(st.meanUs(), 2); Serial.print(',');
  Serial.print(st.maxUs(), 2); Serial.print(','); Serial.print(st.meanCycles(), 0); Serial.print(',');
  Serial.print(microsMeanUs, 2); Serial.print(',');
  if (stackBytes >= 0) Serial.print(stackBytes);
  Serial.println();
}

template <typename F>
static PerfStat benchRun(const char *name, int reps, F &&fn)
{
  int32_t stack = perfStackDepth(fn); // also works as a warm-up run
  PerfStat st;
  uint32_t u0 = micros();
  for (int i = 0; i < reps; i++) {
    uint32_t c0 = perfCycles();
    fn();
    st.add(perfCycles() - c0);
  }
  printBench(name, st, (float)(micros() - u0) / reps, stack);
  return st;
}

#endif /* WAD_PERF_H */
