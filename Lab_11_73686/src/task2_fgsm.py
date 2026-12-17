import os
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from task1_corruption import CNN, get_loaders, accuracy, DEVICE, RES_DIR

torch.manual_seed(0)

EPSILONS = [0, 0.01, 0.02, 0.05, 0.1]
TRAIN_EPS = 0.03


def fgsm(model, x, y, eps):
    x = x.clone().detach().requires_grad_(True)
    loss = F.cross_entropy(model(x), y)
    grad = torch.autograd.grad(loss, x)[0]
    return (x + eps * grad.sign()).clamp(0, 1).detach()


def fgsm_accuracy(model, loader, eps):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        x_adv = fgsm(model, x, y, eps)
        with torch.no_grad():
            correct += (model(x_adv).argmax(1) == y).sum().item()
        total += y.numel()
    return correct / total


def adversarial_train(model, loader, epochs=3, eps=TRAIN_EPS):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for ep in range(epochs):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            model.eval()
            x_adv = fgsm(model, x, y, eps)
            model.train()
            half = x.size(0) // 2
            x_mix = torch.cat([x[:half], x_adv[half:]])
            opt.zero_grad()
            F.cross_entropy(model(x_mix), y).backward()
            opt.step()
        print(f"adv epoch {ep + 1}/{epochs} done")
    return model


if __name__ == "__main__":
    train_loader, test_loader = get_loaders()

    std_model = CNN().to(DEVICE)
    std_model.load_state_dict(torch.load(os.path.join(RES_DIR, "mnist_cnn.pt"), map_location=DEVICE))

    adv_model = CNN().to(DEVICE)
    adv_model = adversarial_train(adv_model, train_loader, epochs=3)
    torch.save(adv_model.state_dict(), os.path.join(RES_DIR, "mnist_cnn_adv.pt"))

    rows = []
    curves = {}
    for name, m in [("Standard", std_model), ("Adversarial training", adv_model)]:
        accs = []
        for eps in EPSILONS:
            acc = fgsm_accuracy(m, test_loader, eps)
            accs.append(acc)
            rows.append({"model": name, "epsilon": eps, "accuracy": round(acc, 4)})
            print(f"{name} eps={eps}: acc={acc:.4f}")
        curves[name] = accs

    plt.figure(figsize=(6, 4))
    for name, accs in curves.items():
        plt.plot(EPSILONS, accs, marker="o", label=name)
    plt.xlabel("FGSM epsilon")
    plt.ylabel("Test accuracy")
    plt.title("FGSM robustness")
    plt.ylim(0, 1.02)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RES_DIR, "task2_fgsm_curves.png"), dpi=150)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES_DIR, "task2_fgsm_results.csv"), index=False)

    clean_std = curves["Standard"][0]
    clean_adv = curves["Adversarial training"][0]
    rob_std = fgsm_accuracy(std_model, test_loader, TRAIN_EPS)
    rob_adv = fgsm_accuracy(adv_model, test_loader, TRAIN_EPS)
    tradeoff = pd.DataFrame([
        {"model": "Standard", "clean_acc": round(clean_std, 4), f"robust_acc (eps={TRAIN_EPS})": round(rob_std, 4)},
        {"model": "Adversarial training", "clean_acc": round(clean_adv, 4), f"robust_acc (eps={TRAIN_EPS})": round(rob_adv, 4)},
    ])
    tradeoff.to_csv(os.path.join(RES_DIR, "task2_tradeoff.csv"), index=False)
    print(tradeoff.to_string(index=False))