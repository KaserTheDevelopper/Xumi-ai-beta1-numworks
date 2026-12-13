CC = arm-none-eabi-gcc
BUILD_DIR = output
NWLINK = npx --yes -- nwlink@0.0.16

SRCS = src/main.c src/gru_engine.c
OBJS = $(patsubst src/%.c,$(BUILD_DIR)/%.o,$(SRCS))

CFLAGS = -std=c11 -Os -Wall -Wextra
CFLAGS += -fdata-sections -ffunction-sections
CFLAGS += $(shell $(NWLINK) eadk-cflags)

LDFLAGS = -Wl,--relocatable -nostartfiles --specs=nano.specs
LDFLAGS += -Wl,-e,main -Wl,-u,eadk_app_name -Wl,-u,eadk_app_icon -Wl,-u,eadk_api_level
LDFLAGS += -Wl,--gc-sections -lm

all: $(BUILD_DIR)/xumi_ai.nwa

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/icon.o: src/icon.png | $(BUILD_DIR)
	$(NWLINK) png-icon-o $< $@

$(BUILD_DIR)/%.o: src/%.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/xumi_ai.nwa: $(OBJS) $(BUILD_DIR)/icon.o
	$(CC) $(CFLAGS) $(LDFLAGS) $^ -o $@

run: $(BUILD_DIR)/xumi_ai.nwa
	$(NWLINK) install-nwa $<

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all run clean
