from sentence_transformers import SentenceTransformer
import faiss
import csv
import os
import numpy

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# memory and indexing files

memory_file = "memories.csv"
index_file = "memory.index"

dimensions = 384

if os.path.exists(index_file):
    index = faiss.read_index(index_file)
else:
    index = faiss.IndexIDMap(faiss.IndexFlatL2(dimensions))

if not os.path.exists(memory_file):
    with open(memory_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id number", "text"]) # what to remember


def save_memory(text):
    memory_id = index.ntotal

    embedding = model.encode([text])
    embedding = numpy.array(embedding, dtype="float32")

    index.add_with_ids(embedding, numpy.array([memory_id], dtype="int64"))

    with open(memory_file, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([memory_id, text])

    faiss.write_index(index, index_file)

def retrieve_memory(query):
    if index.ntotal == 0:
        return []

    embedding = model.encode([query])
    embedding = numpy.array(embedding, dtype="float32")

    distances, ids = index.search(embedding, min(10, index.ntotal))

    memories = {}

    with open(memory_file, "r", newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        next(reader)

        for row in reader:
            memories[int(row[0])] = row[1]

    results = []

    for memory_id in ids[0]:
        if memory_id in memories:
            results.append(memories[memory_id])

    return results
