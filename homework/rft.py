from .base_llm import BaseLLM
from .sft import test_model, TokenizedDataset


def load() -> BaseLLM:
    from pathlib import Path

    from peft import PeftModel

    model_name = "rft_model"
    model_path = Path(__file__).parent / model_name

    llm = BaseLLM()
    llm.model = PeftModel.from_pretrained(llm.model, model_path).to(llm.device)
    llm.model.eval()

    return llm

def format_example(prompt: str, answer: str, reasoning: str) -> dict[str, str]:
    example = {
        "question": prompt,
        "answer": reasoning
    }
    return example

def train_model(
    output_dir: str,
    **kwargs,
):
    from peft import LoraConfig, get_peft_model
    # Pulled from here, adjusted with recommended settings:
    # https://huggingface.co/docs/peft/task_guides/lora_based_methods#peft-configuration-and-model
    config = LoraConfig(
        r=16,
        lora_alpha=64,
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM"
    )
    base_model = BaseLLM()
    model = get_peft_model(base_model.model, config)
    model.enable_input_require_grads()

    from transformers import TrainingArguments, Trainer
    args = TrainingArguments(
        gradient_checkpointing=True,
        learning_rate=0.001,
        output_dir=output_dir,
        logging_dir=output_dir,
        report_to="tensorboard",
        num_train_epochs=5,
        per_device_train_batch_size=32
    )
    import json
    from pathlib import Path
    with open(Path(__file__).parent.parent / "data" / "rft.json") as f:
        rft_data = json.load(f)
        
    tokenized_data = TokenizedDataset(
        base_model.tokenizer,
        rft_data,
        format_example
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized_data
    )
    trainer.train()
    # It's actually trainer.save_model, not trainer.save:
    # https://huggingface.co/docs/transformers/main_classes/trainer#transformers.Trainer.save_model
    trainer.save_model("homework/rft_model")
    test_model("homework/rft_model")


if __name__ == "__main__":
    from fire import Fire

    Fire({"train": train_model, "test": test_model, "load": load})
