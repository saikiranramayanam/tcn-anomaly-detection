import matplotlib.pyplot as plt

losses = [
    0.073,
    0.025,
    0.013,
    0.008
]

plt.plot(losses)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title("Training Loss")

plt.show()