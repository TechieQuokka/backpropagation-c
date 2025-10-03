# Makefile for Neural Network Backpropagation

# 컴파일러 설정
CC = gcc
CFLAGS = -Wall -Wextra -O2 -I./include
LDFLAGS = -lm

# 디렉토리 설정
SRC_DIR = src
INC_DIR = include
OBJ_DIR = obj
BIN_DIR = bin

# 타겟 실행 파일
TARGET = $(BIN_DIR)/backprop

# 소스 파일
SOURCES = $(wildcard $(SRC_DIR)/*.c)
OBJECTS = $(SOURCES:$(SRC_DIR)/%.c=$(OBJ_DIR)/%.o)

# 헤더 파일
HEADERS = $(wildcard $(INC_DIR)/*.h)

# 기본 타겟
.PHONY: all
all: directories $(TARGET)

# 디렉토리 생성
.PHONY: directories
directories:
	@mkdir -p $(OBJ_DIR)
	@mkdir -p $(BIN_DIR)

# 실행 파일 생성
$(TARGET): $(OBJECTS)
	$(CC) $(OBJECTS) -o $@ $(LDFLAGS)
	@echo Build complete: $(TARGET)

# 오브젝트 파일 생성
$(OBJ_DIR)/%.o: $(SRC_DIR)/%.c $(HEADERS)
	$(CC) $(CFLAGS) -c $< -o $@

# 실행
.PHONY: run
run: all
	@echo ""
	@echo "========================================"
	@echo "Running Neural Network Program"
	@echo "========================================"
	@$(TARGET)

# 정리
.PHONY: clean
clean:
	rm -rf $(OBJ_DIR) $(BIN_DIR)
	@echo "Clean complete"

# 도움말
.PHONY: help
help:
	@echo Available targets:
	@echo   all      - Build the program (default)
	@echo   run      - Build and run the program
	@echo   clean    - Remove build artifacts
	@echo   help     - Show this help message
