# chaîne classique du notebook 04, reprise telle quelle pour la démonstration
import platform
import re
import sys
from pathlib import Path

import cv2
import pytesseract

# imgutils.py est à la racine du dépôt
RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
import imgutils
from imgutils import opencv_resize, get_receipt_contour, contour_to_rect, wrap_perspective, bw_scanner

# chemin à donner seulement sur Windows (sur Mac, Tesseract est trouvé dans le PATH)
if platform.system() == "Windows":
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# les résultats des notebooks ont été obtenus avec Tesseract 5.4.1: message dans le terminal seulement
VERSION_TESSERACT = str(pytesseract.get_tesseract_version())
if not VERSION_TESSERACT.startswith("5.4.1"):
    print(f"Attention: Tesseract {VERSION_TESSERACT}, les notebooks ont été exécutés avec la 5.4.1")

MOTIF_MONTANT = r"\d+[.,]\d{2}\b"
SEUIL_PART_CONTOUR = 10


def lire_image(chemin):
    image = cv2.imread(str(chemin))
    if image is None:
        raise FileNotFoundError(f"image introuvable ou illisible: {chemin}")
    return image


def extraire_bords(image, hauteur=500, taille_flou=3):
    # image des bords et ratio de réduction
    ratio = hauteur / image.shape[0]
    reduite = opencv_resize(image, ratio)
    grise = cv2.cvtColor(reduite, cv2.COLOR_BGR2GRAY)
    floue = cv2.GaussianBlur(grise, (taille_flou, taille_flou), 0)
    noyau = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dilatee = cv2.dilate(floue, noyau)
    bords = cv2.Canny(dilatee, 100, 100, apertureSize=3)
    return bords, ratio


def trouver_contour_recu(bords):
    # contour à 4 sommets parmi les 10 plus grands, None s'il n'y en a pas
    contours, _ = cv2.findContours(bords, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    plus_grands = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
    return get_receipt_contour(plus_grands)


def redresser_recu(image, contour, ratio):
    # contour_to_rect lit resize_ratio dans imgutils: à mettre à jour pour chaque image
    imgutils.resize_ratio = ratio
    rect = contour_to_rect(contour)
    redresse = wrap_perspective(image.copy(), rect)
    return bw_scanner(redresse)


def diagnostiquer(image, hauteur=500):
    # image réduite avec le contour retenu en vert, et part de l'image qu'il couvre
    bords, ratio = extraire_bords(image, hauteur)
    reduite = opencv_resize(image, ratio)
    contour = trouver_contour_recu(bords)
    if contour is None:
        return reduite, None
    cv2.drawContours(reduite, [contour], -1, (0, 200, 0), 3)
    return reduite, 100 * cv2.contourArea(contour) / bords.size


def preparer_recu(image, repli=True, seuil=SEUIL_PART_CONTOUR):
    # image noir et blanc à lire, et méthode utilisée
    bords, ratio = extraire_bords(image)
    contour = trouver_contour_recu(bords)
    part = 0.0 if contour is None else 100 * cv2.contourArea(contour) / bords.size
    if repli and part < seuil:
        return bw_scanner(image), "image entière"
    if contour is None:
        raise ValueError("aucun contour à 4 sommets")
    return redresser_recu(image, contour, ratio), "contour"


def lire_texte(image_bw, facteur=2):
    agrandie = cv2.resize(image_bw, None, fx=facteur, fy=facteur, interpolation=cv2.INTER_CUBIC)
    return pytesseract.image_to_string(agrandie)


def trouver_montants(texte):
    return [float(m.replace(",", ".")) for m in re.findall(MOTIF_MONTANT, texte)]


def extraire_total(texte):
    # règle de l'énoncé: le plus grand montant lu
    montants = trouver_montants(texte)
    return max(montants) if montants else None


def traiter_recu(chemin, repli=True):
    image = lire_image(chemin)
    recu_bw, methode = preparer_recu(image, repli)
    texte = lire_texte(recu_bw)
    return extraire_total(texte), texte, methode, recu_bw
