from dataset import get_dataloaders


train_loader, test_loader = get_dataloaders(
    batch_size=128,
    num_workers=4
)


print("Train batches:", len(train_loader))
print("Test batches:", len(test_loader))

images, labels = next(iter(train_loader))

print("Train image batch shape:", images.shape)
print("Train label batch shape:", labels.shape)

test_images, test_labels = next(iter(test_loader))

print("Test image batch shape:", test_images.shape)
print("Test label batch shape:", test_labels.shape)

print("Pixel minimum:", images.min().item())
print("Pixel maximum:", images.max().item())