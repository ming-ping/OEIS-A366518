CC ?= cc
CFLAGS ?= -O2
PYTHON ?= python3
TOOLS := code/burnside/isc code/burnside/iscb code/burnside/iscc code/burnside/iscw \
         code/burnside/twc code/burnside/untw code/burnside/tp \
         code/strata/st code/strata/u64bound code/archive_check/slc3

.PHONY: all tools quick archive slices clean

all: tools

tools: $(TOOLS)

$(TOOLS): %: %.c
	$(CC) $(CFLAGS) -o $@ $<

quick: tools
	$(PYTHON) code/burnside/assemble9.py
	$(PYTHON) code/demo/demo.py

archive: tools
	$(PYTHON) code/archive_check/run_all.py

slices: tools
	cd code/archive_check && SLC=slc3 $(PYTHON) slicecheck.py 81 80 79 78

clean:
	rm -f $(TOOLS)
