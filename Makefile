# Makefile for Community Detection Evaluation Pipeline

# Detect operating system
UNAME_S := $(shell uname -s)

# Compiler and flags based on OS
ifeq ($(UNAME_S),Darwin)
    # macOS with Homebrew libomp
    CC = clang
    OPENMP_FLAGS = -Xpreprocessor -fopenmp
    OPENMP_LIBS = -lomp
    # Try to find libomp installation paths
    BREW_PREFIX := $(shell brew --prefix 2>/dev/null || echo "/usr/local")
    LIBOMP_PREFIX := $(shell brew --prefix libomp 2>/dev/null || echo "$(BREW_PREFIX)")
    CFLAGS = -O3 -Wall -Wextra -std=c99 $(OPENMP_FLAGS) -I$(LIBOMP_PREFIX)/include
    LDFLAGS = -lm $(OPENMP_LIBS) -L$(LIBOMP_PREFIX)/lib
else ifeq ($(UNAME_S),Linux)
    # Linux with GCC
    CC = gcc
    CFLAGS = -O3 -Wall -Wextra -std=c99 -fopenmp
    LDFLAGS = -lm -fopenmp
else
    # Default (assume GCC-like compiler)
    CC = gcc
    CFLAGS = -O3 -Wall -Wextra -std=c99 -fopenmp
    LDFLAGS = -lm -fopenmp
endif

TARGET = evaluation_pipeline
SOURCE = evaluation_pipeline.c

# Default target
all: $(TARGET)

# Compile the main program
$(TARGET): $(SOURCE)
	@echo "Compiling for $(UNAME_S)..."
	$(CC) $(CFLAGS) -o $(TARGET) $(SOURCE) $(LDFLAGS)
	@echo "Build successful!"

# Debug version with additional flags
debug: CFLAGS += -g -DDEBUG -O0
debug: $(TARGET)

# Performance optimized version
performance: CFLAGS += -O3 -march=native -flto
performance: $(TARGET)

# macOS specific target with explicit paths
macos: 
	@echo "Building for macOS with explicit libomp paths..."
	@if [ ! -d "$(LIBOMP_PREFIX)/include" ]; then \
		echo "Error: libomp not found. Please install with: brew install libomp"; \
		exit 1; \
	fi
	clang -O3 -Wall -Wextra -std=c99 -Xpreprocessor -fopenmp \
		-I$(LIBOMP_PREFIX)/include -L$(LIBOMP_PREFIX)/lib \
		-o $(TARGET) $(SOURCE) -lm -lomp
	@echo "macOS build successful!"

# Linux specific target
linux:
	@echo "Building for Linux with GCC..."
	gcc -O3 -Wall -Wextra -std=c99 -fopenmp -o $(TARGET) $(SOURCE) -lm -fopenmp
	@echo "Linux build successful!"

# Check if OpenMP is working
test-openmp:
	@echo "Testing OpenMP support..."
	@echo '#include <omp.h>' > test_omp.c
	@echo '#include <stdio.h>' >> test_omp.c
	@echo 'int main() { printf("OpenMP threads: %d\\n", omp_get_max_threads()); return 0; }' >> test_omp.c
	@if $(CC) $(CFLAGS) -o test_omp test_omp.c $(LDFLAGS) 2>/dev/null; then \
		echo "OpenMP compilation successful!"; \
		./test_omp; \
		rm -f test_omp test_omp.c; \
	else \
		echo "OpenMP compilation failed. Try 'make macos' or 'make linux'"; \
		rm -f test_omp test_omp.c; \
	fi

# Clean build artifacts
clean:
	rm -f $(TARGET) $(TARGET).exe *.o test_omp test_omp.c

# Install (copy to /usr/local/bin)
install: $(TARGET)
	sudo cp $(TARGET) /usr/local/bin/

# Uninstall
uninstall:
	sudo rm -f /usr/local/bin/$(TARGET)

# Run with sample data (requires graph.txt and groundtruth.txt)
run: $(TARGET)
	./$(TARGET) graph.txt groundtruth.txt

# Run with custom thread count
run-threads: $(TARGET)
	./$(TARGET) graph.txt groundtruth.txt none 8

# Check for memory leaks with valgrind (debug version, Linux only)
memcheck: debug
	@if command -v valgrind >/dev/null 2>&1; then \
		valgrind --leak-check=full --show-leak-kinds=all ./$(TARGET) graph.txt groundtruth.txt; \
	else \
		echo "Valgrind not found. Install with: brew install valgrind (macOS) or sudo apt-get install valgrind (Linux)"; \
	fi

# Profile with gprof
profile: CFLAGS += -pg
profile: $(TARGET)

# Show system info and recommended build command
info:
	@echo "System Information:"
	@echo "  OS: $(UNAME_S)"
	@echo "  Compiler: $(CC)"
	@echo "  Homebrew prefix: $(BREW_PREFIX)"
	@echo "  libomp prefix: $(LIBOMP_PREFIX)"
	@echo ""
	@echo "Recommended build commands:"
ifeq ($(UNAME_S),Darwin)
	@echo "  make macos    - Build for macOS with libomp"
	@echo "  make test-openmp - Test OpenMP installation"
else
	@echo "  make linux    - Build for Linux with GCC"
	@echo "  make          - Default build"
endif

# Help target
help:
	@echo "Available targets:"
	@echo "  all          - Build the program (default)"
	@echo "  macos        - Build for macOS with explicit libomp paths"
	@echo "  linux        - Build for Linux with GCC"
	@echo "  debug        - Build debug version with symbols"
	@echo "  performance  - Build optimized version"
	@echo "  test-openmp  - Test OpenMP installation"
	@echo "  clean        - Remove build artifacts"
	@echo "  install      - Install to /usr/local/bin"
	@echo "  uninstall    - Remove from /usr/local/bin"
	@echo "  run          - Run with default files"
	@echo "  run-threads  - Run with 8 threads"
	@echo "  memcheck     - Check for memory leaks"
	@echo "  profile      - Build with profiling enabled"
	@echo "  info         - Show system info and recommendations"
	@echo "  help         - Show this help message"

.PHONY: all debug performance macos linux test-openmp clean install uninstall run run-threads memcheck profile info help