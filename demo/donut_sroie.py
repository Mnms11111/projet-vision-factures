# Donut utilisé tel quel (entraîné sur CORD, sans réentraînement) sur les 30 reçus SROIE du notebook 04
# à lancer une seule fois depuis la racine du dépôt: python demo/donut_sroie.py
# la démo lit ensuite demo/resultats_donut.json, sans relancer le modèle
import json
import re
from pathlib import Path

import pandas as pd
from PIL import Image
from transformers import DonutProcessor, VisionEncoderDecoderModel

RACINE = Path(__file__).resolve().parent.parent
SORTIE = RACINE / "demo" / "resultats_donut.json"
MODELE = "naver-clova-ix/donut-base-finetuned-cord-v2"


def premier_montant(texte):
    # premier nombre avec deux décimales, '1,234.50' donne 1234.5
    trouve = re.search(r"\d[\d,]*\.\d{2}", str(texte).replace(" ", ""))
    return float(trouve.group().replace(",", "")) if trouve else None


processeur = DonutProcessor.from_pretrained(MODELE)
modele = VisionEncoderDecoderModel.from_pretrained(MODELE)
# Donut commence sa réponse par la balise de la tâche apprise: lecture de reçus CORD
debut = processeur.tokenizer("<s_cord-v2>", add_special_tokens=False, return_tensors="pt").input_ids

resultats = {}
for fichier in pd.read_csv(RACINE / "etiquettes.csv")["fichier"]:
    image = Image.open(RACINE / "data" / "sroie" / "SROIE2019" / "test" / "img" / fichier).convert("RGB")
    pixels = processeur(image, return_tensors="pt").pixel_values
    # décodage glouton (pas de tirage au hasard): la même image donne toujours la même réponse
    sortie = modele.generate(pixels, decoder_input_ids=debut, max_length=modele.decoder.config.max_position_embeddings,
                             pad_token_id=processeur.tokenizer.pad_token_id, eos_token_id=processeur.tokenizer.eos_token_id,
                             bad_words_ids=[[processeur.tokenizer.unk_token_id]])
    sequence = processeur.batch_decode(sortie)[0]
    sequence = sequence.replace(processeur.tokenizer.eos_token, "").replace(processeur.tokenizer.pad_token, "")
    champs = processeur.token2json(re.sub(r"<.*?>", "", sequence, count=1).strip())
    # le total est dans le champ total_price, quand Donut en trouve un
    total = champs.get("total", {}) if isinstance(champs, dict) else {}
    if isinstance(total, list):
        total = total[0] if total else {}
    resultats[fichier] = {"total": premier_montant(total.get("total_price")) if isinstance(total, dict) else None,
                          "champs": champs}
    print(f"{fichier}: {resultats[fichier]['total']}")

SORTIE.write_text(json.dumps(resultats, ensure_ascii=False, indent=2))
print(f"Résultats enregistrés dans {SORTIE}")
