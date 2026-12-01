"""Run the full pipeline: generate data -> split -> train -> evaluate."""
from src import evaluate, generate_data, preprocess, train

if __name__ == "__main__":
    print("1) Generating synthetic data");  generate_data.main()
    print("\n2) Splitting train/test");    preprocess.split_data()
    print("\n3) Training model");          train.train()
    print("\n4) Evaluating");              evaluate.evaluate()
