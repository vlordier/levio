CC      = cc
CFLAGS  = -O2 -Wall -Wextra -Werror -Wshadow -Wdouble-promotion -Wformat=2 -std=c11
LDFLAGS = -lm

all: test_numerics test_numerics_bench

test_numerics: test_numerics.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

# Rebuild with -DBENCH to enable the timing section
test_numerics_bench: test_numerics.c
	$(CC) $(CFLAGS) -DBENCH -o $@ $< $(LDFLAGS)

run: test_numerics
	./test_numerics

bench: test_numerics_bench
	./test_numerics_bench --bench

clean:
	rm -f test_numerics test_numerics_bench

.PHONY: all run clean
