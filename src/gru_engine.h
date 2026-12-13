#ifndef GRU_ENGINE_H
#define GRU_ENGINE_H

#include <stdint.h>
#include "model_weights.h"

void gru_reset_state(void);
void gru_step_int8(uint16_t token_id, float out_logits[GRU_VOCAB_SIZE]);
uint16_t gru_sample_argmax(const float logits[GRU_VOCAB_SIZE]);

#endif /* GRU_ENGINE_H */
