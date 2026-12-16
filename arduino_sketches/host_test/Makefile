# Build and run the PC test harness for the on-device training code.
#   make            build ./sim_train
#   make run        train + evaluate (local / FedAvg / centralised)
#   make test       unit tests (gradient check, FedAvg, streaming extractor)
#   make export     write ../window_fl/wad_dataset_a.h and wad_dataset_b.h
#   make final-export FINAL=dataset_diego_test
#                   write ../window_fl/wad_final_a.h (board A's final test set)
#                   from recordings in $(DATA); needs no other recordings
#   make final-eval FINAL=dataset_diego_test
#                   local A / local B / FedAvg / centralised on the final test
#                   set, seeds 1-3 (train/validation come from the .h files)
CC      ?= cc
CFLAGS  ?= -std=c99 -O2 -Wall -Wextra -Wshadow -Wdouble-promotion -D_DEFAULT_SOURCE -D_DARWIN_C_SOURCE
CFLAGS  += $(EXTRA)
LIB_SRC := ../window_fl/features.c ../window_fl/train.c
LIB_HDR := ../window_fl/features.h ../window_fl/train.h ../window_fl/wad_config.h

SKETCH  := ../window_fl/window_fl.ino ../window_fl/ble_protocol.h ../window_fl/perf.h $(LIB_HDR)
DATA    ?= ../../data
FINAL   ?=
SIMFLAGS := -std=gnu++14 -O1 -Wall -Wextra -Iarduino_stubs -Wno-unused-parameter

all: sim_train unit_tests sketch_sim_a sketch_sim_b

sim_train: sim_train.c $(LIB_SRC) $(LIB_HDR)
	$(CC) $(CFLAGS) -o $@ sim_train.c $(LIB_SRC) -lm

unit_tests: unit_tests.c $(LIB_SRC) $(LIB_HDR)
	$(CC) $(CFLAGS) -o $@ unit_tests.c $(LIB_SRC) -lm

lib_c.o: $(LIB_SRC) $(LIB_HDR)
	$(CC) $(CFLAGS) -c ../window_fl/features.c -o features.o && $(CC) $(CFLAGS) -c ../window_fl/train.c -o train.o && touch lib_c.o

# window_fl.ino compiled for the PC against stubbed Arduino/BLE/PDM/IMU APIs
# FORCE: the sketch includes wad_final_a.h only if it exists, which make can't track
sketch_sim_a: sketch_sim.cpp $(SKETCH) lib_c.o FORCE
	$(CXX) $(SIMFLAGS) -DBOARD_ID="'A'" -o $@ sketch_sim.cpp features.o train.o

sketch_sim_b: sketch_sim.cpp $(SKETCH) lib_c.o FORCE
	$(CXX) $(SIMFLAGS) -DBOARD_ID="'B'" -o $@ sketch_sim.cpp features.o train.o

# end-to-end: live inference on a real recording + 2-board FedAvg over a socket
sketch-test: sketch_sim_a sketch_sim_b
	./sketch_test.sh

run: sim_train
	./sim_train --data ../Data

test: unit_tests
	./unit_tests

export: sim_train
	./sim_train --data ../Data --export ../window_fl --quiet

final-export: sim_train
	@test -n "$(FINAL)" || { echo "usage: make final-export FINAL=<folder in $(DATA)>"; exit 1; }
	./sim_train --headers ../window_fl --data $(DATA) --final $(FINAL) --export-final ../window_fl --quiet

final-eval: sim_train
	@test -n "$(FINAL)" || { echo "usage: make final-eval FINAL=<folder in $(DATA)>"; exit 1; }
	@for s in 1 2 3; do ./sim_train --headers ../window_fl --data $(DATA) --final $(FINAL) --seed $$s --quiet | sed -n '/=== Summary/,$$p'; echo; done
	@echo "=== seed 1: confusion matrices on the final test set ==="
	@./sim_train --headers ../window_fl --data $(DATA) --final $(FINAL) --seed 1 | sed -n '/Confusion matrices (final/,/=== FINAL TEST/p' | sed '$$d'

clean:
	rm -f sim_train unit_tests sketch_sim_a sketch_sim_b *.o

FORCE:

.PHONY: all run test export final-export final-eval clean sketch-test FORCE
