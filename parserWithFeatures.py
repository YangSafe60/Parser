import sys
import nltk
from nltk import CFG, ChartParser

# Garante que os recursos necessários do NLTK estejam baixados
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)

# Gramática base (Não-Terminais)
BASE_GRAMMAR = """
S -> NP VP | S Conj S
NP -> Det N | Det N PP | N | N PP | NP Conj NP
VP -> V | V NP | V NP PP | V PP | VP Adv
PP -> P NP
"""

def map_nltk_tag_to_grammar(nltk_tag):
    """
    Mapeia as tags complexas do NLTK (Penn Treebank) para 
    as categorias simples da nossa gramática.
    """
    if nltk_tag.startswith('N') or nltk_tag.startswith('PRP'): return 'N'
    if nltk_tag.startswith('V'): return 'V'
    if nltk_tag.startswith('J'): return 'Adj'
    if nltk_tag.startswith('R'): return 'Adv'
    if nltk_tag in ['DT', 'PRP$']: return 'Det'
    if nltk_tag == 'IN': return 'P'
    if nltk_tag == 'CC': return 'Conj'
    return 'N' # Fallback padrão

def build_grammar(words):
    """
    Gera as regras terminais baseadas nas palavras da frase
    usando o tagger local do NLTK.
    """
    pos_tags = nltk.pos_tag(words)
    
    # Agrupa palavras por categoria simplificada
    terminals = {}
    for word, tag in pos_tags:
        simple_tag = map_nltk_tag_to_grammar(tag)
        if simple_tag not in terminals:
            terminals[simple_tag] = set()
        terminals[simple_tag].add(word)
    
    # Cria as linhas da gramática (ex: N -> 'gato' | 'cão')
    grammar_lines = [BASE_GRAMMAR]
    for tag, word_set in terminals.items():
        words_str = " | ".join(f"'{w}'" for w in word_set)
        grammar_lines.append(f"{tag} -> {words_str}")
        
    return "\n".join(grammar_lines)

def main():
    # 1. Obter entrada
    if len(sys.argv) > 1:
        sentence = " ".join(sys.argv[1:])
    else:
        sentence = input("Sentence: ").strip()

    if not sentence:
        return

    # 2. Processar texto
    words = nltk.word_tokenize(sentence)
    
    # 3. Construir gramática com terminais locais
    full_grammar_text = build_grammar(words)
    
    # 4. Parsear
    try:
        grammar = CFG.fromstring(full_grammar_text)
        parser = ChartParser(grammar)
        trees = list(parser.parse(words))
    except ValueError as e:
        print(f"Erro na gramática: {e}")
        return

    # 5. Saída Simples (Texto)
    if trees:
        print(f"\nEncontradas {len(trees)} árvores de análise:\n")
        for i, tree in enumerate(trees):
            print(f"--- Árvore {i+1} ---")
            tree.pretty_print() # Visualização ASCII no terminal
            print("\n")
    else:
        print("Nenhuma estrutura gramatical encontrada para esta frase.")

if __name__ == "__main__":
    main()