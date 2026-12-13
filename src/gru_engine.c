#include "gru_engine.h"
#include <math.h>

/* États et tampons statiques en RAM (zéro malloc) */
static float h_state[GRU_HIDDEN_DIM];
static float xh_buf[GRU_INPUT_DIM + GRU_HIDDEN_DIM];
static float z_gate[GRU_HIDDEN_DIM];
static float r_gate[GRU_HIDDEN_DIM];
static float h_cand[GRU_HIDDEN_DIM];

static inline float fast_sigmoid(float x) {
    if (x < -12.0f) return 0.0f;
    if (x > 12.0f)  return 1.0f;
    return 1.0f / (1.0f + expf(-x));
}

static inline float fast_tanh(float x) {
    return tanhf(x);
}

static float dot_int8_row(const int8_t *row, const float *vec, int len, float scale) {
    int32_t acc = 0;
    for (int i = 0; i < len; i++) {
        float v = vec[i] * 64.0f;
        if (v > 127.0f) v = 127.0f;
        if (v < -127.0f) v = -127.0f;
        acc += (int32_t)row[i] * (int32_t)v;
    }
    return ((float)acc / 64.0f) * scale;
}

void gru_reset_state(void) {
    for (int i = 0; i < GRU_HIDDEN_DIM; i++) {
        h_state[i] = 0.0f;
    }
}

void gru_step_int8(uint16_t token_id, float out_logits[GRU_VOCAB_SIZE]) {
    const int xh_len = GRU_INPUT_DIM + GRU_HIDDEN_DIM;
    uint16_t tok = (token_id < GRU_VOCAB_SIZE) ? token_id : 0;

    /* 1. Projection d'entrée + état caché précédent */
    for (int i = 0; i < GRU_INPUT_DIM; i++) {
        int idx = (i * GRU_VOCAB_SIZE + tok) % (GRU_VOCAB_SIZE * GRU_HIDDEN_DIM);
        xh_buf[i] = (float)W_OUT[idx] * W_O_SCALE;
    }
    for (int j = 0; j < GRU_HIDDEN_DIM; j++) {
        xh_buf[GRU_INPUT_DIM + j] = h_state[j];
    }

    /* 2. Portes z et r */
    for (int h = 0; h < GRU_HIDDEN_DIM; h++) {
        const int8_t *wz_row = &W_Z[h * xh_len];
        const int8_t *wr_row = &W_R[h * xh_len];
        z_gate[h] = fast_sigmoid(dot_int8_row(wz_row, xh_buf, xh_len, W_Z_SCALE) + (float)B_Z[h] * W_Z_SCALE);
        r_gate[h] = fast_sigmoid(dot_int8_row(wr_row, xh_buf, xh_len, W_R_SCALE) + (float)B_R[h] * W_R_SCALE);
    }

    /* 3. Vecteur candidat avec porte r appliquée à h_state */
    for (int j = 0; j < GRU_HIDDEN_DIM; j++) {
        xh_buf[GRU_INPUT_DIM + j] = r_gate[j] * h_state[j];
    }

    for (int h = 0; h < GRU_HIDDEN_DIM; h++) {
        const int8_t *wh_row = &W_H[h * xh_len];
        h_cand[h] = fast_tanh(dot_int8_row(wh_row, xh_buf, xh_len, W_H_SCALE) + (float)B_H[h] * W_H_SCALE);
        h_state[h] = (1.0f - z_gate[h]) * h_state[h] + z_gate[h] * h_cand[h];
    }

    /* 4. Logits de sortie */
    for (int v = 0; v < GRU_VOCAB_SIZE; v++) {
        const int8_t *wo_row = &W_OUT[v * GRU_HIDDEN_DIM];
        float sum = (float)B_OUT[v] * W_O_SCALE;
        for (int h = 0; h < GRU_HIDDEN_DIM; h++) {
            sum += (float)wo_row[h] * W_O_SCALE * h_state[h];
        }
        out_logits[v] = sum;
    }
}

uint16_t gru_sample_argmax(const float logits[GRU_VOCAB_SIZE]) {
    uint16_t best_id = 0;
    float best_val = logits[0];
    for (uint16_t i = 1; i < GRU_VOCAB_SIZE; i++) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_id = i;
        }
    }
    return best_id;
}
