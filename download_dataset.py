from datasets import load_dataset

# Login using e.g. `huggingface-cli login` to access this dataset
ds = load_dataset("M1keR/arxiv_papers_filtered-en")
# Save the dataset to a file
ds.save_to_disk("arxiv_papers_filtered-en")

print(ds.head())