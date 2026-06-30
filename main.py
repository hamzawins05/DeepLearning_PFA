from training.train_mlp import train_mlp


def main() -> None:
    print("=" * 50)
    print("PROJET DEEP LEARNING - MLP AVEC PYTORCH")
    print("=" * 50)

    train_mlp(
        epochs=50,
        batch_size=32,
        learning_rate=1e-3,
        test_size=0.2,
        random_state=42,
    )


if __name__ == "__main__":
    main()
