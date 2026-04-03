from .cot import CoTModel
from .data import Dataset
import json
import math
def generate_dataset(output_json: str, oversample: int = 10, temperature: float = 0.6):
    cot = CoTModel("HuggingFaceTB/SmolLM2-1.7B-Instruct")
    train_data = Dataset("train")
    train_data_qs = [cot.format_prompt(item[0]) for item in train_data]
    train_data_ans = [item[1] for item in train_data]

    generated = cot.batched_generate(train_data_qs, oversample, temperature)
    with open("data/raw_generations.json", "w") as f:
        json.dump(generated, f)
    # with open("data/raw_generations.json", "r") as f:
    #     generated = json.load(f)

    correct_data = []
    for i in range(len(train_data_ans)):
        question = train_data[i][0]
        correct_answer = train_data_ans[i]
        for attempt in generated[i]:
            numerical_answer = cot.parse_answer(attempt)
            if math.isnan(numerical_answer):
                continue
            if (abs(correct_answer - numerical_answer) / abs(correct_answer)) < .075:
                correct_data.append([
                    question,
                    correct_answer,
                    attempt
                    ])

    with open(output_json, "w") as f:
        json.dump(correct_data, f)

if __name__ == "__main__":
    from fire import Fire

    Fire(generate_dataset)
