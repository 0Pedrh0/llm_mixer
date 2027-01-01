from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import numpy as np

def load_model(model_name):
    "Importe le modèle 'model_name' et son tokenizer associé "

    # Vérifier si un gpu est disponible
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Importer le modèle
    print("Importation du modèle ", model_name, "...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype="auto")
    print("Modèle importé avec succès")

    # Mettre le modèle sur gpu si disponible
    model = model.to(device)

    return model, tokenizer

def get_hidden_states(model, tokenizer, text):
    """Renvoie les vecteurs de chaque token, à chaque étape du modèle.

    Forme : (n_layers + 1, nombre de tokens, tokens_size)
    - indice 0 : les embeddings, avant la première couche
    - indices 1 à n_layers : la sortie de chaque couche
    """
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)

    # hidden_states contient n_layers + 1 tenseurs de forme (1, nombre de tokens, tokens_size)
    hidden_states = torch.cat(outputs.hidden_states)

    return hidden_states.float().cpu().numpy()

def vectorize_answer(model, tokenizer, question, answer, system):
    """Renvoie la moyenne des activations de la réponse, par couche : (37, 2560).

    Qwen lit la consigne, la question et la réponse, mais seuls les tokens
    de la réponse entrent dans la moyenne.
    """
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    n_prompt = len(tokenizer.encode(text))      # nombre de tokens de text
    hidden_states = get_hidden_states(model, tokenizer, text + answer)    # activations de text + answer
    answer_states = hidden_states[:, n_prompt:]     # seulement à partir de n_prompt, sur l'axe des tokens

    return answer_states.mean(axis=1)

def compute_tone_matrix(model, tokenizer, df, tone, system):
    """Calcule les vecteurs d'un ton, un par couche : (n_layers + 1, tokens_size).

    Vecteur du ton = moyenne des réponses dans ce ton - moyenne des réponses neutres.

    - df : un DataFrame avec les colonnes "question", "neutral" et celle du ton
    - tone : le nom de la colonne du ton, par exemple "sarcastic"
    - system : la consigne donnée à Qwen, la même pour les deux réponses
    """
    n = len(df)

    # Configuration du modèle (pour récupérer le nombre de layers et la taille de chaque token)
    config = model.config

    num_layers = config.num_hidden_layers
    tokens_size = config.hidden_size

    neutral_matrices = np.zeros((n, num_layers + 1, tokens_size))
    tone_matrices = np.zeros((n, num_layers + 1, tokens_size))

    for i, (_, row) in enumerate(df.iterrows()):
        # Même consigne pour les deux : seule la réponse change
        neutral_matrices[i] = vectorize_answer(model, tokenizer, row["question"], row["neutral"], system)
        tone_matrices[i] = vectorize_answer(model, tokenizer, row["question"], row[tone], system)

    # Moyenne sur les questions
    neutral_mean = neutral_matrices.mean(axis=0)
    tone_mean = tone_matrices.mean(axis=0)

    # Un vecteur de ton par couche
    tone_matrix = tone_mean - neutral_mean

    return tone_matrix


def generate_response(model, tokenizer, prompt, matrix, layer, coef, system):
    """Génère la réponse de Qwen en modifiant son ton.

    Pendant la génération, ajoute coef * matrix[layer] à la sortie de
    layers[layer-1]. Les poids du modèle ne changent pas.

    - prompt : la question posée à Qwen
    - matrix : les vecteurs de ton, un tenseur de forme (37, 2560)
    - layer : l'indice de la couche dans matrix, de 1 à 36
    - coef : l'intensité du ton ; 0 redonne la réponse d'origine
    - system : la consigne générale donnée à Qwen avant la question

    Renvoie le texte de la réponse, sans le prompt.
    """
    vector = torch.as_tensor(matrix[layer], device=model.device, dtype=model.dtype)

    def update_activation(module, inputs, outputs):
        return outputs + coef * vector

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    handle = model.model.layers[layer - 1].register_forward_hook(update_activation)
    try:
        generated_ids = model.generate(**model_inputs, max_new_tokens=150, do_sample=False, repetition_penalty=1.1)
    finally:
        handle.remove()

    # On ne garde que la réponse, sans le prompt
    new_tokens = generated_ids[0][model_inputs.input_ids.shape[1]:]

    return tokenizer.decode(new_tokens, skip_special_tokens=True)
