import nltk
import sys
import json
import os
import re
from dotenv import load_dotenv
import contextlib
import io
import google.generativeai as genai
from nltk.tree import Tree
import tkinter as tk

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise RuntimeError("GOOGLE_API_KEY não está definida no .env ou nas variáveis de ambiente.")
genai.configure(api_key=api_key)
model = genai.GenerativeModel("gemini-2.5-flash")

with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    nltk.download("punkt_tab", quiet=True)


def ask_genai(text: str) -> str:
    response = model.generate_content({"role": "user", "parts": [text]})
    return response.text


SIMPLE_NONTERMINALS = """
S -> NP VP | S Conj S

NP -> Det NP | Det Nom | Nom | NP Adv
Nom -> Adj Nom | N | Nom PP | Nom Adv

VP -> V | V NP | V NP PP | V PP | VP Adv | VP Conj VP

PP -> P NP | PP Adv
"""

COMPLEX_NONTERMINALS = """
S -> NP VP | S Conj S | Adv S | S Adv | VP

NP -> Det NP | Det Nom | Nom | NP Adv | NP PP | Adv NP | NP Conj NP
Nom -> Adj Nom | N | Nom PP | Nom Adv | Adv Nom | Det

VP -> V
VP -> V NP
VP -> V PP
VP -> V NP PP
VP -> VP Adv
VP -> Adv VP
VP -> VP Conj VP
VP -> VP NP
VP -> V S
VP -> VP PP
VP -> V Adv
VP -> V Adv NP

PP -> P NP | PP Adv
"""


def build_terminals_for_words(words):
    unique_words = sorted({w.lower() for w in words})

    prompt = f"""
Classifica as seguintes palavras em categorias gramaticais simples.

Palavras:
{unique_words}

Categorias possíveis (usa exatamente estes labels):
- "Adj" para adjetivos
- "Adv" para advérbios
- "Conj" para conjunções
- "Det" para determinantes / artigos / pronomes possessivos ("a", "the", "my", etc.)
- "N" para nomes / pronomes
- "P" para preposições
- "V" para verbos

Devolve APENAS um objeto JSON no formato:
{{
  "palavra1": "Categoria",
  "palavra2": "Categoria",
  ...
}}

Regras:
- Todas as palavras da lista têm de aparecer exatamente uma vez como chave.
- Não devolvas texto extra, nem explicações, nem blocos de código.
"""

    raw = ask_genai(prompt).strip()
    raw = raw.replace("```json", "").replace("```", "").strip()

    try:
        mapping = json.loads(raw)
    except json.JSONDecodeError:
        mapping = dict.fromkeys(unique_words, "N")

    for w in unique_words:
        if w not in mapping:
            mapping[w] = "N"

    categories = {
        "Adj": [],
        "Adv": [],
        "Conj": [],
        "Det": [],
        "N": [],
        "P": [],
        "V": [],
    }

    for word, cat in mapping.items():
        cat = cat.strip()
        if cat not in categories:
            cat = "N"
        categories[cat].append(word)

    lines = []
    max_per_line = 7

    for cat, ws in categories.items():
        if not ws:
            continue
        ws = sorted(set(ws))
        for i in range(0, len(ws), max_per_line):
            chunk = ws[i:i + max_per_line]
            options = " | ".join(f"\"{w}\"" for w in chunk)
            lines.append(f"{cat} -> {options}")

    return "\n".join(lines)


def preprocess(sentence):
    sentence = sentence.lower()
    words = nltk.word_tokenize(sentence)
    return [word for word in words if any(c.isalpha() for c in word)]


def np_chunk(tree):
    chunks = []
    for subtree in tree.subtrees():
        if subtree.label() == "NP":
            if not list(subtree.subtrees(lambda t, parent=subtree: t != parent and t.label() == "NP")):
                chunks.append(subtree)
    return chunks


def _split_by_conjunctions(part):
    subparts = re.split(r'\b(while|and|but|until)\b', part)
    clauses = []
    buffer = ""
    for chunk in subparts:
        chunk = chunk.strip()
        if not chunk:
            continue
        if chunk in {"while", "and", "but", "until"}:
            if buffer:
                clauses.append(buffer.strip())
                buffer = ""
        else:
            buffer = f"{buffer} {chunk}".strip() if buffer else chunk
    if buffer:
        clauses.append(buffer.strip())
    return clauses

def split_clauses(raw_sentence: str):
    s = raw_sentence.strip()
    s = re.sub(r'[!?]', '.', s)
    parts = [p.strip() for p in re.split(r'[.,;:]', s) if p.strip()]
    clauses = []
    for part in parts:
        clauses.extend(_split_by_conjunctions(part))
    return clauses


def parse_sentence(words, terminals, nonterminals):
    grammar_text = nonterminals + "\n" + terminals
    try:
        grammar = nltk.CFG.fromstring(grammar_text)
    except Exception:
        return [], grammar_text, None

    parser = nltk.ChartParser(grammar)
    try:
        trees = list(parser.parse(words))
    except ValueError:
        trees = []

    return trees, grammar_text, parser


def collect_unique_trees(trees):
    unique = []
    seen = set()
    for t in trees:
        rep = t.pformat(margin=1000000)
        if rep not in seen:
            seen.add(rep)
            unique.append(t)
    return unique


def _build_tree_nodes(tree, nodes, edges, leaves_order, node_id_counter, depth=0):
    node_id = node_id_counter[0]
    node_id_counter[0] += 1
    label = tree.label() if isinstance(tree, Tree) else str(tree)
    is_leaf = not isinstance(tree, Tree)
    nodes[node_id] = {
        "label": label,
        "depth": depth,
        "children": [],
        "is_leaf": is_leaf,
        "x": 0,
        "y": 0,
    }
    if isinstance(tree, Tree):
        for child in tree:
            child_id = _build_tree_nodes(child, nodes, edges, leaves_order, node_id_counter, depth + 1)
            nodes[node_id]["children"].append(child_id)
            edges.append((node_id, child_id))
    else:
        leaves_order.append(node_id)
    return node_id

def _assign_internal_x(nodes, node_id):
    node = nodes[node_id]
    if node["is_leaf"] or not node["children"]:
        return node["x"]
    xs = [_assign_internal_x(nodes, c) for c in node["children"]]
    node["x"] = sum(xs) / len(xs)
    return node["x"]

def build_tree_layout(tree: Tree, width, height):
    nodes = {}
    edges = []
    leaves_order = []
    node_id_counter = [0]

    root_id = _build_tree_nodes(tree, nodes, edges, leaves_order, node_id_counter, 0)
    max_depth = max(n["depth"] for n in nodes.values()) if nodes else 0

    if not leaves_order:
        leaves_order = [root_id]

    margin_x, margin_y = 80, 80
    usable_width = width - 2 * margin_x
    step_x = usable_width / max(1, len(leaves_order) - 1)
    for i, leaf_id in enumerate(leaves_order):
        nodes[leaf_id]["x"] = int(margin_x + i * step_x)

    _assign_internal_x(nodes, root_id)
    usable_height = height - 180
    level_step = usable_height / max(1, max_depth or 1)
    for nid, info in nodes.items():
        info["y"] = int(margin_y + info["depth"] * level_step)
    return nodes, edges, root_id


def node_colors(label, is_leaf):
    if is_leaf:
        return "#1e1e1e", "#aaaaaa", "#f5f5f5"
    if label == "S":
        return "#3b1f24", "#e57373", "#f5f5f5"
    if label == "NP":
        return "#1f3142", "#64b5f6", "#f5f5f5"
    if label == "VP":
        return "#1f3a32", "#81c784", "#f5f5f5"
    if label == "PP":
        return "#3a341f", "#ffd54f", "#f5f5f5"
    return "#2b2b2b", "#b0bec5", "#f5f5f5"


def create_round_rect(canvas, x1, y1, x2, y2, radius=10, **kwargs):
    r = min(radius, (x2 - x1) / 2, (y2 - y1) / 2)
    points = [
        x1 + r, y1,
        x2 - r, y1,
        x2, y1,
        x2, y1 + r,
        x2, y2 - r,
        x2, y2,
        x2 - r, y2,
        x1 + r, y2,
        x1, y2,
        x1, y2 - r,
        x1, y1 + r,
        x1, y1,
    ]
    return canvas.create_polygon(points, smooth=True, splinesteps=24, **kwargs)


def visualize_trees_tk(trees):
    if not trees:
        return
    width, height = 1200, 800
    root = tk.Tk()
    root.title("Parse Trees (Dark Mode)")
    root.configure(bg="#121212")

    canvas = tk.Canvas(root, width=width, height=height, bg="#121212", highlightthickness=0)
    canvas.pack(fill="both", expand=True)

    info_var = tk.StringVar()
    info_label = tk.Label(root, textvariable=info_var, anchor="w", bg="#1e1e1e", fg="#f5f5f5")
    info_label.pack(fill="x", side="bottom")

    layouts = [build_tree_layout(t, width, height) for t in trees]
    current_index = 0

    def draw_legend():
        x0, y0 = 40, height - 60
        items = [
            ("Sentence (S)", "#3b1f24", "#e57373"),
            ("Noun Phrase (NP)", "#1f3142", "#64b5f6"),
            ("Verb Phrase (VP)", "#1f3a32", "#81c784"),
            ("Prep. Phrase (PP)", "#3a341f", "#ffd54f"),
            ("Other Non-terminals", "#2b2b2b", "#b0bec5"),
            ("Word (Terminal)", "#1e1e1e", "#aaaaaa"),
        ]
        offset_x = 0
        for label, fill, outline in items:
            create_round_rect(canvas, x0 + offset_x, y0, x0 + offset_x + 40, y0 + 18,
                              radius=6, fill=fill, outline=outline, width=1)
            canvas.create_text(x0 + offset_x + 55, y0 + 9, text=label, anchor="w",
                               font=("Arial", 9), fill="#f5f5f5")
            offset_x += 170  # espaço maior para os textos longos

    def draw_tree(index):
        canvas.delete("all")
        nodes, edges, _ = layouts[index]
        for parent_id, child_id in edges:
            p, c = nodes[parent_id], nodes[child_id]
            x1, y1 = p["x"], p["y"] + 15
            x2, y2 = c["x"], c["y"] - 15
            mid_y = (y1 + y2) / 2
            canvas.create_line(x1, y1, x1, mid_y, fill="#555555", width=2)
            canvas.create_line(x1, mid_y, x2, mid_y, fill="#555555", width=2)
            canvas.create_line(x2, mid_y, x2, y2, fill="#555555", width=2)

        for nid, info in nodes.items():
            x, y = info["x"], info["y"]
            label = info["label"]
            fill, outline, text_color = node_colors(label, info["is_leaf"])
            text = canvas.create_text(x, y, text=label, font=("Arial", 12), fill=text_color)
            bbox = canvas.bbox(text)
            if bbox:
                x1, y1, x2, y2 = bbox
                padding_x, padding_y = 14, 6
                rect = create_round_rect(canvas, x1 - padding_x, y1 - padding_y,
                                         x2 + padding_x, y2 + padding_y,
                                         radius=10, fill=fill, outline=outline, width=1.5)
                canvas.tag_lower(rect, text)

        draw_legend()
        info_var.set(f"Tree {index + 1} / {len(trees)}   (← / → para navegar, Esc para sair)")

    def on_key(event):
        nonlocal current_index
        if event.keysym == "Right":
            current_index = (current_index + 1) % len(trees)
            draw_tree(current_index)
        elif event.keysym == "Left":
            current_index = (current_index - 1) % len(trees)
            draw_tree(current_index)
        elif event.keysym == "Escape":
            root.destroy()

    root.bind("<Key>", on_key)
    draw_tree(current_index)
    root.mainloop()


def main():
    if len(sys.argv) == 2:
        with open(sys.argv[1]) as f:
            raw_sentence = f.read().strip()
    else:
        raw_sentence = input("Sentence: ").strip()
    words_full = preprocess(raw_sentence)
    terminals = build_terminals_for_words(words_full)
    all_trees = []

    trees, _, parser = parse_sentence(words_full, terminals, SIMPLE_NONTERMINALS)
    if not trees:
        trees, _, parser = parse_sentence(words_full, terminals, COMPLEX_NONTERMINALS)
    if not trees:
        clauses = split_clauses(raw_sentence)
        for clause in clauses:
            words = preprocess(clause)
            try:
                all_trees.extend(list(parser.parse(words)))
            except Exception:
                pass
    else:
        all_trees.extend(trees)

    unique_trees = collect_unique_trees(all_trees)
    if unique_trees:
        visualize_trees_tk(unique_trees)
    else:
        print("Could not parse sentence.")


if __name__ == "__main__":
    main()
