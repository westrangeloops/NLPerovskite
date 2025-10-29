from datasets import load_from_disk
import re

# Load the dataset from disk (faster than downloading)
ds = load_from_disk("arxiv_papers_filtered-en")

# Now use it like any Hugging Face dataset
print(f"Original dataset size: {len(ds['train'])}")

# Row keys are dict_keys(['added', 'created', 'id', 'metadata', 'source', 'text', 'category', 'num_tokens'])
# Metadata keys are dict_keys(['authors', 'license', 'provenance', 'submitter', 'url'])
# Filter the dataset to only include papers that have the category 'cond-mat' and 'Perovskite' in the title or text, text is not the abstract but the full text of the paper...
# All the text information is in the text column, including the title and abstract.
# Case-insensitive filter: search for 'perovskite' in lowercase version of the text
# Since title, abstract, and full text are all in the text field, this will match anywhere
# Use batched=True for better performance on large datasets - processes batches at a time
def filter_perovskite(batch):
    """Filter function that works on batches - returns list of booleans"""
    categories = batch["category"]
    texts = batch["text"]
    return [
        re.match(r"^cond-mat\.", cat) is not None and "perovskite" in text.lower()
        for cat, text in zip(categories, texts)
    ]

ds = ds.filter(
    filter_perovskite,
    batched=True,  # Process in batches for better performance
    batch_size=10000,  # Process 10000 examples at a time
    desc="Filtering for cond-mat perovskite papers"
)
print(f"Filtered dataset size (cond-mat + perovskite): {len(ds['train'])}")

# Save the filtered dataset to a file
ds.save_to_disk("arxiv_papers_en_perovskite")