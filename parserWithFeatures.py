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
    
    # Cria as linhas da gramática (ex