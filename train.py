import argparse
from pathlib import Path
import numpy as np
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from model_utils import make_simple_cnn

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='preprocessed', help='preprocessed folder (X.npy,y.npy)')
    p.add_argument('--save', default='checkpoints/asl_model.h5')
    p.add_argument('--epochs', type=int, default=20)
    args = p.parse_args()
    data_path = Path(args.data)
    X = np.load(data_path / 'X.npy')
    y = np.load(data_path / 'y.npy')
    classes = [l.strip() for l in open(data_path / 'classes.txt').read().splitlines()]
    num_classes = len(classes)
    print('Classes:', num_classes)

    idx = np.arange(len(X))
    np.random.shuffle(idx)
    split = int(0.8 * len(X))
    train_idx, val_idx = idx[:split], idx[split:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    datagen = ImageDataGenerator(rotation_range=15, width_shift_range=0.1, height_shift_range=0.1, zoom_range=0.1)
    model = make_simple_cnn(input_shape=X.shape[1:], num_classes=num_classes)

    ckpt = ModelCheckpoint(args.save, save_best_only=True, monitor='val_loss')
    es = EarlyStopping(patience=6, restore_best_weights=True)

    model.fit(datagen.flow(X_train, y_train, batch_size=32),
              validation_data=(X_val, y_val),
              epochs=args.epochs, callbacks=[ckpt, es])
    print('Training done. Model saved to', args.save)

if __name__ == '__main__':
    main()
