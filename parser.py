import nltk
import sys

TERMINALS = """
Adj -> "country" | "dreadful" | "enigmatical" | "little" | "moist" | "red"
Adv -> "down" | "here" | "never"
Conj -> "and" | "until"
Det -> "a" | "an" | "his" | "my" | "the"
N -> "armchair" | "companion" | "day" | "door" | "hand" | "he" | "himself"
N -> "holmes" | "home" | "i" | "mess" | "paint" | "palm" | "pipe" | "she"
N -> "smile" | "thursday" | "walk" | "we" | "word"
P -> "at" | "before" | "in" | "of" | "on" | "to"
V -> "arrived" | "came" | "chuckled" | "had" | "lit" | "said" | "sat"
V -> "smiled" | "tell" | "were"
"""

NONTERMINALS = """
S -> NP VP | S Conj S

NP -> Det NP | Det Nom | Nom | NP Adv
Nom -> Adj Nom | N | Nom PP | Nom Adv

VP -> V | V NP | V NP PP | V PP | VP Adv | VP Conj VP

PP -> P NP | PP Adv
"""

grammar = nltk.CFG.fromstring(NONTERMINALS + TERMINALS)
parser = nltk.ChartParser(grammar)


def main():
    if len(sys.argv) == 2:
        with open(sys.argv[1]) as f:
            s = f.read()
    else:
        s = input("Sentence: ")

    s = preprocess(s)

    try:
        trees = list(parser.parse(s))
    except ValueError as e:
        print(e)
        return
    if not trees:
        print("Could not parse sentence.")
        return

    for tree in trees:
        tree.pretty_print()
        print("Noun Phrase Chunks")
        for np in np_chunk(tree):
            print(" ".join(np.flatten()))


def preprocess(sentence):
    sentence = sentence.lower()
    words = nltk.word_tokenize(sentence)
    words = [word for word in words if any(c.isalpha() for c in word)]
    return words


def np_chunk(tree):
    chunks = []
    for subtree in tree.subtrees():
        if subtree.label() == "NP":
            # Check if subtree contains no smaller NP subtrees
            if not list(subtree.subtrees(lambda t: t != subtree and t.label() == "NP")):
                chunks.append(subtree)
    return chunks


if __name__ == "__main__":
    main()
