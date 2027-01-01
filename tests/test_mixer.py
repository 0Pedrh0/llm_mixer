import numpy as np
import pandas as pd
import pytest
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from mixer import compute_tone_matrix, generate_response, get_hidden_states

SYSTEM = "Tu es un assistant neutre."


@pytest.fixture(scope="module")
def tiny():
    """Un Qwen3 miniature, aux poids aléatoires, et le vrai tokenizer."""
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    config = Qwen3Config(
        vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    )
    return Qwen3ForCausalLM(config).eval(), tokenizer


def test_hidden_states_shape(tiny):
    model, tokenizer = tiny
    hidden_states = get_hidden_states(model, tokenizer, "Bonjour à tous")
    assert hidden_states.shape[0] == 5    # 4 couches + les embeddings
    assert hidden_states.shape[2] == 32

def test_same_answers_give_zero(tiny):
    model, tokenizer = tiny
    df = pd.DataFrame({
        "question": ["Quel temps fait-il ?", "Et demain ?"],
        "neutral": ["Il fait beau.", "Il fera moche."],
        "sarcastic": ["Il fait beau.", "Il fera moche."],
    })

    tone_matrix = compute_tone_matrix(model, tokenizer, df, "sarcastic", SYSTEM)

    assert tone_matrix.shape == (5, 32)
    assert np.allclose(tone_matrix, 0)

def test_coef_zero_ignores_vector(tiny):
    model, tokenizer = tiny
    prompt = "Quel temps fait-il ?"

    # Générer deux matrices aléatoires
    matrix_1 = np.random.randn(5, 32)
    matrix_2 = np.random.randn(5, 32)

    # Générer deux réponses avec les deux matrices
    response_1 = generate_response(model, tokenizer, prompt, matrix_1, layer=2, coef=0, system=SYSTEM)
    response_2 = generate_response(model, tokenizer, prompt, matrix_2, layer=2, coef=0, system=SYSTEM)

    assert response_1 == response_2

def test_hook_is_removed(tiny):
    model, tokenizer = tiny
    prompt = "Quel temps fait-il ?"

    # Même matrice à chaque lancement : le résultat ne dépend pas du hasard
    np.random.seed(0)
    matrix = np.random.randn(5, 32)

    before = generate_response(model, tokenizer, prompt, matrix, layer=2, coef=0, system=SYSTEM)
    steered = generate_response(model, tokenizer, prompt, matrix, layer=2, coef=50, system=SYSTEM)
    after = generate_response(model, tokenizer, prompt, matrix, layer=2, coef=0, system=SYSTEM)

    assert steered != before    # le vecteur a bien agi
    assert after == before      # il ne reste rien du hook
