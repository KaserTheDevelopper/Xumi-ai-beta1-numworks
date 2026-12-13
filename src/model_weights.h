#ifndef MODEL_WEIGHTS_H
#define MODEL_WEIGHTS_H

#include <stdint.h>

#define GRU_INPUT_DIM  128
#define GRU_HIDDEN_DIM 64
#define GRU_VOCAB_SIZE 128

/* Facteurs d'échelle (dequantization INT8 -> float) stockés en Flash */
static const float W_Z_SCALE = 0.015625f;
static const float W_R_SCALE = 0.015625f;
static const float W_H_SCALE = 0.015625f;
static const float W_O_SCALE = 0.015625f;

/* Matrices de poids en Flash (.rodata) : [sortie][entrée] */
static const int8_t W_Z[(GRU_HIDDEN_DIM) * (GRU_INPUT_DIM + GRU_HIDDEN_DIM)] = { 0 };
static const int8_t B_Z[GRU_HIDDEN_DIM] = { 0 };

static const int8_t W_R[(GRU_HIDDEN_DIM) * (GRU_INPUT_DIM + GRU_HIDDEN_DIM)] = { 0 };
static const int8_t B_R[GRU_HIDDEN_DIM] = { 0 };

static const int8_t W_H[(GRU_HIDDEN_DIM) * (GRU_INPUT_DIM + GRU_HIDDEN_DIM)] = { 0 };
static const int8_t B_H[GRU_HIDDEN_DIM] = { 0 };

static const int8_t W_OUT[(GRU_VOCAB_SIZE) * (GRU_HIDDEN_DIM)] = { 0 };
static const int8_t B_OUT[GRU_VOCAB_SIZE] = { 0 };

#endif /* MODEL_WEIGHTS_H */
