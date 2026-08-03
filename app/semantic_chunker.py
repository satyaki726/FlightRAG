from pathlib import Path
import re
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')


def file_reader():
    script_dir = Path(__file__).resolve().parent
    data_folder = script_dir.parent / "docs"
    docs_arr = []
    for file_path in data_folder.glob("*.md"):
        print(f"Reading: {file_path.name}")

        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()
            docs_arr.append(text)
    return docs_arr


def sentence_splitter(doc):
    sentences = re.split(r'(?<=[.])\s+', doc)
    return sentences


def semantic_chunk():
    docs_arr = file_reader()
    semantic_chunks_docs = []
    for doc in docs_arr:
        sentences = sentence_splitter(doc)
        embed_arr = [np.array(model.encode(sentence)).reshape(1, -1) for sentence in sentences]
        semantic_chunks = []
        for i in range(len(sentences)):
            if i == 0:
                semantic_chunks.append([sentences[i]])
            else:
                val = cosine_similarity(embed_arr[i - 1], embed_arr[i])
                if val[0][0] > 0.5:
                    semantic_chunks[-1].append(sentences[i])
                else:
                    semantic_chunks.append([sentences[i]])
        semantic_chunks_docs.append(semantic_chunks)
    docs = []
    for doc in semantic_chunks_docs:
        doc_chunk = [" ".join(chunk) for chunk in doc]
        docs.append(doc_chunk)
    return docs

