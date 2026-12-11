# Build and run the PC test harness for the on-device training code.
#   make            build ./sim_train
#   make run        train + evaluate (local / FedAvg / centralised)
#   make test       unit tests (gradient check, FedAvg, streaming extractor)
#   make export     write ../window_fl/wad_dataset_a.h and wad_dataset_b.h
CC      ?= cc
CFLAGS  ?= -std=c99 -O2 -Wall -Wextra -Wshadow -Wdouble-promotion -D_DEFAULT_SOURCE -D_DARWIN_C_SOURCE
CFLAGS  += $(EXTRA)
LIB_SRC := ../window_fl/features.c ../window_fl/train.c
LIB_HDR := ../window_fl/features.h ../window_fl/train.h ../window_fl/wad_config.h

SKETCH  := ../window_fl/window_fl.ino ../window_fl/ble_protocol.h $(LIB_HDR)
SIMFLAGS := -std=gnu++14 -O1 -Wall -Wextra -Iarduino_stubs -Wno-unused-parameter

all: sim_train unit_tests sketch_sim_a sketch_sim_b

sim_train: sim_train.c $(LIB_SRC) $(LIB_HDR)
	$(CC) $(CFLAGS) -o $@ sim_train.c $(LIB_SRC) -lm

unit_tests: unit_tests.c $(LIB_SRC) $(LIB_HDR)
	$(CC) $(CFLAGS) -o $@ unit_tests.c $(LIB_SRC) -lm

lib_c.o: $(LIB_SRC) $(LIB_HDR)
	$(CC) $(CFLAGS) -c ../window_fl/features.c -o features.o && $(CC) $(CFLAGS) -c ../window_fl/train.c -o train.o && touch lib_c.o

# window_fl.ino compiled for the PC against stubbed Arduino/BLE/PDM/IMU APIs
sketch_sim_a: sketch_sim.cpp $(SKETCH) lib_c.o
	$(CXX) $(SIMFLAGS) -DBOARD_ID="'A'" -o $@ sketch_sim.cpp features.o train.o

sketch_sim_b: sketch_sim.cpp $(SKETCH) lib_c.o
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

clean:
	rm -f sim_train unit_tests sketch_sim_a sketch_sim_b *.o

.PHONY: all run test export clean sketch-test
