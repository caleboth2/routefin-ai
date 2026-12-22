import json
import re
import unicodedata
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

PREFIX_ORDER_REF_RE = re.compile(
    r"\b(?:cmd|ord|fac|inv|col)[-_]?\d{3,}\b",
    re.IGNORECASE,
)

PROSE_ORDER_REF_RE = re.compile(
    r"\b(?:commande|colis|suivi|facture|tracking)"
    r"\s*(?:n[°o]|#|numero)?\s*[:#]?\s*([a-z0-9-]*\d{3,})\b"
    r"|#(\d{3,})\b",
    re.IGNORECASE,
)

# Exception étroite : questions générales de paiement sans numéro de commande
# ("Puis-je régler ma commande avec PayPal ?"), jamais "commande en attente".
GENERIC_PAYMENT_ORDER_RE = re.compile(
    r"\b(?:puis-je|peut-on|est-il possible de|comment)\s+"
    r"(?:regler|payer)\s+ma\s+commande\s+"
    r"(?:(?:avec|par|via)\b|en\s+(?:\d+\s*x|plusieurs\s+fois)\b)",
    re.IGNORECASE,
)

PERSONAL_INTENT_RE = re.compile(
    r"\b(?:"
    r"ma commande|mon colis|mon suivi|ma facture|mon remboursement|"
    r"mon compte|mon panier|ma livraison|"
    r"ou est mon|ou en est ma|statut de ma|statut de mon"
    r")\b",
    re.IGNORECASE,
)

SKU_RE = re.compile(r"\b[a-z]{2,5}-\d{3,5}\b", re.IGNORECASE)

AMOUNT_RE = re.compile(
    r"\b(\d+(?:[\s.,]\d{1,3})*)\s*"
    r"(euros?|eur|€|fcfa|xaf|xof|dollars?|usd|\$|cad)"
    r"(?=$|[\s,.;:?!)/])",
    re.IGNORECASE,
)

SPEC_OR_DURATION_RE = re.compile(
    r"\b(\d+(?:[.,]\d+)?)\s*"
    r"(go|gb|to|tb|mo|w|hz|bar|pa|pouces?|h|heures?|j|jours?|mois|ans?|x)\b",
    re.IGNORECASE,
)

# Modèles spécifiques de produits (ordre indifférent : tout est normalisé).
MODEL_PATTERNS: tuple[tuple[str, str], ...] = (
    ("iphone 15", r"\biphone\s*15\b"),
    ("iphone 14", r"\biphone\s*14\b"),
    ("iphone 16", r"\biphone\s*16\b"),
    ("galaxy s24", r"\bgalaxy\s*s24\b"),
    ("galaxy s23", r"\bgalaxy\s*s23\b"),
    ("pixel 8a", r"\bpixel\s*8a\b"),
    ("redmi note 13 pro", r"\bredmi\s*note\s*13(?:\s*pro)?\b"),
    ("macbook air m2", r"\bmacbook\s*air(?:\s*13)?(?:\s*m2)?\b"),
    ("thinkpad e14", r"\bthinkpad\s*e14\b"),
    ("vivobook 15", r"\bvivobook\s*15\b"),
    ("wh-1000xm5", r"\bwh[-\s]?1000xm5\b"),
    ("tune 770nc", r"\btune\s*770nc\b"),
    ("airpods pro 2", r"\bairpods\s*pro(?:\s*2)?\b"),
    ("ultrasharp u2723qe", r"\b(?:ultrasharp\s*)?u2723qe\b"),
    ("24mr400-b", r"\b24mr400(?:-b)?\b"),
    ("dreame d10 plus", r"\bdreame\s*d10(?:\s*plus)?\b"),
    ("dedica arte ec885", r"\b(?:dedica(?:\s*arte)?|ec885)\b"),
    ("anker 735", r"\banker\s*735\b"),
    ("revodok 1071", r"\brevodok\s*1071\b"),
)

# Zones géographiques (canonisées pour distinguer pays/villes critiques).
LOCATION_ALIASES: dict[str, tuple[str, ...]] = {
    "france": ("france", "metropolitaine", "hexagone"),
    "paris": ("paris",),
    "lyon": ("lyon",),
    "marseille": ("marseille",),
    "bordeaux": ("bordeaux",),
    "toulouse": ("toulouse",),
    "belgique": ("belgique", "bruxelles"),
    "luxembourg": ("luxembourg",),
    "suisse": ("suisse", "geneve", "lausanne", "zurich"),
    "ue": ("ue", "union europeenne", "europe"),
    "cameroun": ("cameroun", "cameroon"),
    "douala": ("douala",),
    "yaounde": ("yaounde",),
    "senegal": ("senegal", "dakar"),
    "cote_ivoire": ("cote d'ivoire", "cote divoire", "abidjan"),
    "maroc": ("maroc", "casablanca", "rabat"),
    "canada": ("canada", "quebec", "montreal"),
    "afrique": ("afrique",),
}

UNIT_ALIASES: dict[str, str] = {
    "euro": "eur",
    "euros": "eur",
    "€": "eur",
    "eur": "eur",
    "dollar": "usd",
    "dollars": "usd",
    "$": "usd",
    "usd": "usd",
    "fcfa": "xaf",
    "xaf": "xaf",
    "xof": "xof",
    "cad": "cad",
    "gb": "go",
    "go": "go",
    "tb": "to",
    "to": "to",
    "mo": "mo",
    "heure": "h",
    "heures": "h",
    "h": "h",
    "jour": "j",
    "jours": "j",
    "j": "j",
    "an": "an",
    "ans": "an",
    "pouce": "in",
    "pouces": "in",
}

DEFAULT_BRANDS: frozenset[str] = frozenset(
    {
        "apple",
        "samsung",
        "google",
        "xiaomi",
        "lenovo",
        "asus",
        "sony",
        "jbl",
        "dell",
        "lg",
        "dreame",
        "delonghi",
        "de'longhi",
        "anker",
        "ugreen",
    }
)


def normalize_text(text: str) -> str:
    """Minuscules sans accents ni apostrophes typographiques."""
    cleaned = text.replace("\u2019", "'").replace("\u2018", "'")
    decomposed = unicodedata.normalize("NFKD", cleaned)
    ascii_ish = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", ascii_ish).strip().lower()


def load_catalog_brands(
    catalog_path: Path | str = "data/catalog_fr.json",
) -> set[str]:
    """Charge dynamiquement les marques du catalogue."""
    brands = set(DEFAULT_BRANDS)
    path = Path(catalog_path)
    if not path.exists():
        return brands
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        for product in data.get("products", []):
            norm = normalize_text(str(product.get("brand", "")))
            if norm:
                brands.add(norm)
                brands.add(norm.replace("'", ""))
    except Exception:
        return brands
    return brands


class EntityFingerprint(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    is_personal_order: bool = False
    order_refs: frozenset[str] = Field(default_factory=frozenset)
    skus: frozenset[str] = Field(default_factory=frozenset)
    brands: frozenset[str] = Field(default_factory=frozenset)
    products: frozenset[str] = Field(default_factory=frozenset)
    locations: frozenset[str] = Field(default_factory=frozenset)
    amounts: frozenset[str] = Field(default_factory=frozenset)
    specs_or_durations: frozenset[str] = Field(default_factory=frozenset)

    def conflicts_with(self, other: "EntityFingerprint") -> str | None:
        """Retourne le nom du champ divergent si un cache hit est risqué."""
        if self.is_personal_order or other.is_personal_order:
            return "personal_order"
        for field_name in (
            "order_refs",
            "skus",
            "products",
            "brands",
            "locations",
            "amounts",
            "specs_or_durations",
        ):
            if getattr(self, field_name) != getattr(other, field_name):
                return field_name
        return None


def _normalize_number(raw: str) -> str:
    compact = re.sub(r"\s+", "", raw).replace(",", ".")
    return compact.rstrip("0").rstrip(".") if "." in compact else compact


def extract_entities(
    text: str,
    *,
    known_brands: set[str] | frozenset[str] = DEFAULT_BRANDS,
) -> EntityFingerprint:
    """Extrait les entités critiques e-commerce pour bloquer les faux hits."""
    norm = normalize_text(text)

    # 1. Références explicites CMD/ORD/FAC/INV/COL avant les SKU.
    order_refs = {
        re.sub(r"\s+", "", m.group(0).upper()) for m in PREFIX_ORDER_REF_RE.finditer(norm)
    }
    norm_no_prefix = PREFIX_ORDER_REF_RE.sub(" ", norm)

    # 2. SKU catalogue (ex. PHN-101) — retrait insensible à la casse
    #    avant la recherche en prose ("J'ai commandé PHN-101").
    skus = frozenset(m.group(0).upper() for m in SKU_RE.finditer(norm_no_prefix))
    norm_no_skus = SKU_RE.sub(" ", norm_no_prefix)

    # 3. Références commande/colis en prose (ex. "commande #98765").
    for m in PROSE_ORDER_REF_RE.finditer(norm_no_skus):
        val = m.group(1) or m.group(2)
        if val:
            order_refs.add(re.sub(r"\s+", "", val.upper()))

    norm_for_personal = GENERIC_PAYMENT_ORDER_RE.sub(" ", norm_no_skus)
    is_personal = bool(order_refs) or bool(PERSONAL_INTENT_RE.search(norm_for_personal))

    amounts = frozenset(
        f"{_normalize_number(m.group(1))}{UNIT_ALIASES.get(m.group(2).lower(), m.group(2).lower())}"
        for m in AMOUNT_RE.finditer(norm)
    )

    specs = frozenset(
        f"{_normalize_number(m.group(1))}{UNIT_ALIASES.get(m.group(2).lower(), m.group(2).lower())}"
        for m in SPEC_OR_DURATION_RE.finditer(norm)
    )

    products: set[str] = set()
    for canonical, pattern in MODEL_PATTERNS:
        if re.search(pattern, norm):
            products.add(canonical)

    brands: set[str] = set()
    for brand in known_brands:
        escaped = re.escape(brand)
        if re.search(rf"\b{escaped}\b", norm):
            brands.add(brand.replace("'", ""))

    locations: set[str] = set()
    for canonical, aliases in LOCATION_ALIASES.items():
        for alias in aliases:
            if re.search(rf"\b{re.escape(alias)}\b", norm):
                locations.add(canonical)
                break

    return EntityFingerprint(
        is_personal_order=is_personal,
        order_refs=frozenset(order_refs),
        skus=skus,
        brands=frozenset(brands),
        products=frozenset(products),
        locations=frozenset(locations),
        amounts=amounts,
        specs_or_durations=specs,
    )


def canonicalize_product_aliases(text: str) -> str:
    """Remplace les synonymes produits connus par leur nom canonique pour l'embedding.

    Préserve la casse et les accents du reste de la phrase pour le tokenizer multilingue.
    """
    result = text
    for canonical, pattern in MODEL_PATTERNS:
        if canonical in result.lower():
            continue
        result = re.sub(pattern, canonical, result, flags=re.IGNORECASE)
    return result
