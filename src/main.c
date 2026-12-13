#include <eadk.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include "gru_engine.h"

const char eadk_app_name[] __attribute__((section(".rodata.eadk_app_name"))) = "Xumi AI Term";
const uint32_t eadk_api_level __attribute__((section(".rodata.eadk_api_level"))) = 0;

/* Couleurs RGB565 */
#define COL_BLACK     ((eadk_color_t)0x0000)
#define COL_WHITE     ((eadk_color_t)0xFFFF)
#define COL_GREEN     ((eadk_color_t)0x07E0)
#define COL_TURQUOISE ((eadk_color_t)0x07FF)

#define SCREEN_W 320
#define SCREEN_H 240
#define CHAR_W   6
#define CHAR_H   12
#define COLS     (SCREEN_W / CHAR_W)
#define ROWS     ((SCREEN_H - 16) / CHAR_H)

static char term_lines[ROWS][COLS + 1];
static uint16_t term_colors[ROWS][COLS];
static int cur_row = 0;
static int cur_col = 0;
static char prompt_buf[36];
static int prompt_len = 0;

static void clear_terminal_buffer(void) {
    for (int r = 0; r < ROWS; r++) {
        for (int c = 0; c < COLS; c++) {
            term_lines[r][c] = ' ';
            term_colors[r][c] = COL_WHITE;
        }
        term_lines[r][COLS] = '\0';
    }
    cur_row = 0;
    cur_col = 0;
}

static void scroll_up(void) {
    for (int r = 1; r < ROWS; r++) {
        memcpy(term_lines[r - 1], term_lines[r], COLS + 1);
        memcpy(term_colors[r - 1], term_colors[r], sizeof(uint16_t) * COLS);
    }
    for (int c = 0; c < COLS; c++) {
        term_lines[ROWS - 1][c] = ' ';
        term_colors[ROWS - 1][c] = COL_WHITE;
    }
    cur_row = ROWS - 1;
    cur_col = 0;
}

static void term_putc(char ch, eadk_color_t color) {
    if (ch == '\n' || ch == '\r') {
        cur_row++;
        cur_col = 0;
        if (cur_row >= ROWS) {
            scroll_up();
        }
        return;
    }
    if (ch == '\b') {
        if (cur_col > 0) {
            cur_col--;
            term_lines[cur_row][cur_col] = ' ';
        }
        return;
    }
    if (cur_col >= COLS) {
        cur_row++;
        cur_col = 0;
        if (cur_row >= ROWS) {
            scroll_up();
        }
    }
    term_lines[cur_row][cur_col] = ch;
    term_colors[cur_row][cur_col] = color;
    cur_col++;
}

static void term_print(const char *s, eadk_color_t color) {
    while (*s) {
        term_putc(*s++, color);
    }
}

static void draw_glyph_6x12(int x, int y, char ch, eadk_color_t fg) {
    eadk_rect_t bg_rect = {
        .x = (uint16_t)x,
        .y = (uint16_t)y,
        .width = CHAR_W,
        .height = CHAR_H
    };
    eadk_display_push_rect_uniform(bg_rect, COL_BLACK);

    if (ch > 32 && ch < 127) {
        char buf[2] = { ch, '\0' };
        eadk_point_t pt = { .x = (uint16_t)x, .y = (uint16_t)y };
        eadk_display_draw_string(buf, pt, false, fg, COL_BLACK);
    }
}

static void render_screen(const char *status_text) {
    eadk_rect_t top_bar = { .x = 0, .y = 0, .width = SCREEN_W, .height = 14 };
    eadk_display_push_rect_uniform(top_bar, COL_BLACK);
    eadk_point_t st_pt = { .x = 4, .y = 1 };
    eadk_display_draw_string(status_text, st_pt, false, COL_TURQUOISE, COL_BLACK);

    for (int r = 0; r < ROWS; r++) {
        int py = 16 + r * CHAR_H;
        for (int c = 0; c < COLS; c++) {
            char ch = term_lines[r][c];
            if (ch != ' ') {
                draw_glyph_6x12(c * CHAR_W, py, ch, term_colors[r][c]);
            }
        }
    }
}

static void print_prompt(void) {
    term_print("nxlxg@numworks", COL_GREEN);
    term_print(":", COL_TURQUOISE);
    term_print("~", COL_WHITE);
    term_print("$ ", COL_GREEN);
}

static void run_inference_burst(int max_tokens) {
    static float logits[GRU_VOCAB_SIZE];
    uint16_t tok = (prompt_len > 0) ? (uint8_t)prompt_buf[prompt_len - 1] : 65;

    term_putc('\n', COL_WHITE);
    for (int i = 0; i < max_tokens; i++) {
        gru_step_int8(tok, logits);
        tok = gru_sample_argmax(logits);
        char out_ch = (char)(32 + (tok % 95));
        term_putc(out_ch, COL_WHITE);
        render_screen("GRU-INT8 | FLASH-WEIGHTS | ACTIVE");
        eadk_timing_msleep(25);
    }
    term_putc('\n', COL_WHITE);
    print_prompt();
    prompt_len = 0;
    render_screen("GRU-INT8 | READY (EXE=GEN, BACK=DEL)");
}

int main(int argc, char *argv[]) {
    (void)argc;
    (void)argv;

    eadk_display_push_rect_uniform((eadk_rect_t){0, 0, SCREEN_W, SCREEN_H}, COL_BLACK);
    clear_terminal_buffer();
    gru_reset_state();

    term_print("Xumi Terminal AI v0.1 (STM32H725)\n", COL_TURQUOISE);
    term_print("Weights: Flash INT8 | RAM: Static\n", COL_GREEN);
    print_prompt();
    render_screen("GRU-INT8 | READY (EXE=GEN, BACK=DEL)");

    eadk_keyboard_state_t prev_state = eadk_keyboard_scan();

    while (true) {
        eadk_keyboard_state_t state = eadk_keyboard_scan();

        if ((eadk_keyboard_state_key_down(state, eadk_key_exe) && !eadk_keyboard_state_key_down(prev_state, eadk_key_exe)) ||
            (eadk_keyboard_state_key_down(state, eadk_key_ok) && !eadk_keyboard_state_key_down(prev_state, eadk_key_ok))) {
            run_inference_burst(24);
        }

        if (eadk_keyboard_state_key_down(state, eadk_key_backspace) &&
            !eadk_keyboard_state_key_down(prev_state, eadk_key_backspace)) {
            if (prompt_len > 0) {
                prompt_len--;
                term_putc('\b', COL_WHITE);
                render_screen("GRU-INT8 | READY (EXE=GEN, BACK=DEL)");
            }
        }

        const eadk_key_t num_keys[10] = {
            eadk_key_zero, eadk_key_one, eadk_key_two, eadk_key_three, eadk_key_four,
            eadk_key_five, eadk_key_six, eadk_key_seven, eadk_key_eight, eadk_key_nine
        };
        for (int d = 0; d < 10; d++) {
            if (eadk_keyboard_state_key_down(state, num_keys[d]) &&
                !eadk_keyboard_state_key_down(prev_state, num_keys[d])) {
                if (prompt_len < (int)sizeof(prompt_buf) - 1) {
                    char ch = (char)('0' + d);
                    prompt_buf[prompt_len++] = ch;
                    term_putc(ch, COL_WHITE);
                    render_screen("GRU-INT8 | TYPING...");
                }
            }
        }

        prev_state = state;
        eadk_timing_msleep(20);
    }

    return 0;
}
