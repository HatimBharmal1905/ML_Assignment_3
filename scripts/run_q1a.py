from src.data_loader import get_dataloaders
from src.models.mlp import MLP, count_parameters
from src.train_utils import seed_everything, train_classifier, plot_curves, get_device

def main():
    seed_everything()
    train, val, _ = get_dataloaders(batch_size=64, num_workers=0)
    models = {"mlp_shallow_wide": MLP((512,)), "mlp_deep_narrow": MLP((450,450))}
    for name, model in models.items():
        print(name, "parameters:", count_parameters(model))
        trained, rows = train_classifier(model, train, val, epochs=30, lr=1e-3,
                                          run_name=name, device=get_device())
        plot_curves(rows, f"results/figures/{name}_curves.png", name)
if __name__ == "__main__": main()
