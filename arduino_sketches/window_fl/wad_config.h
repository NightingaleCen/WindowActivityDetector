/* Shared compile-time configuration for Arduino firmware and host_test. */
#ifndef WAD_CONFIG_H
#define WAD_CONFIG_H

#define WAD_NUM_CLASSES 4 /* 0 background, 1 open, 2 close, 3 knock */

#define WAD_AUDIO_RATE_HZ 16000
#define WAD_AUDIO_FRAME 512 /* 32 ms frame */
#define WAD_AUD_FRAMES 31   /* ~1.0 s */
#define WAD_IMU_WIN 120     /* ~1.0 s at 119 Hz */

#ifndef WAD_NUM_FEATURES
#define WAD_NUM_FEATURES 3
#endif
#ifndef WAD_SELECTED_FEATURES
#define WAD_SELECTED_FEATURES \
    { WAD_F_IMU_LOG_PEAK, WAD_F_AUD_LOG_RMS_MEAN, WAD_F_AUD_ZCR }
#endif

#ifndef WAD_HIDDEN
#define WAD_HIDDEN 8
#endif

#endif /* WAD_CONFIG_H */
