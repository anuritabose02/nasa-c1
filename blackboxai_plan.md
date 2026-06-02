## Information gathered
- Project structure includes configs, preprocessing/phase3 labelers, and a GAN training notebook `notebooks/05_training.ipynb`.
- `configs/model_config.json` matches the model hyperparameters used in the notebook (seq_len=30, input_dim=14, hidden_dim=24, latent_dim=24, num_layers=3, num_classes=4, embed_dim=8).
- `notebooks/05_training.ipynb` defines:
  - Dataset uses `labels_train.npy` as `dtype=torch.long` class indices.
  - Embedder/Recovery/Supervisor/Generator/Discriminator modules (GRU-based).
  - Phase 1 AE pretraining, Phase 2 Supervisor pretraining, Phase 3 joint GAN training.
- Potential high-probability issues seen in the notebook code:
  - In Phase 3: `z = torch.randn(BATCH_SIZE, SEQ_LEN, LATENT_DIM)` hardcodes batch size; dataloader batches may differ from 64 depending on dataset size (despite `drop_last=True`, it still assumes exactly 64 always).
  - GAN training uses `D_fake = discriminator(H_hat_s, c_batch)` but discriminator loss is computed on `D_real` and `D_fake` (names are reassigned), which is OK but fragile.
  - Generator uses `Generator(z, c)` where `c` is integer class indices; ensure `labels` range is `[0, num_classes-1]`.
  - Discriminator uses GRU and returns `(B,T,1)` logits; BCEWithLogitsLoss expects matching shapes.

## Plan
1. **Locate the exact failing point** in `notebooks/05_training.ipynb`:
   - Identify the cell that throws the error and capture its error message/trace.
   - If the error is not directly visible, re-run the notebook or extract the failing cell logic and validate tensor shapes.
2. **Validate tensor shapes and indices at runtime** by adding minimal debug assertions in the notebook:
   - Assert `c_batch.min() >= 0`, `c_batch.max() < NUM_CLASSES`.
   - Assert `x_batch.shape == (B, SEQ_LEN, INPUT_DIM)`.
   - Assert `z.shape == (B, SEQ_LEN, LATENT_DIM)` where `B = x_batch.size(0)` (remove hardcoding).
   - Assert discriminator outputs shapes compatible with BCEWithLogitsLoss.
3. **Implement the core fix** (most likely):
   - Replace hardcoded `torch.randn(BATCH_SIZE, SEQ_LEN, LATENT_DIM)` with `torch.randn(x_batch.size(0), SEQ_LEN, LATENT_DIM, device=DEVICE)`.
   - Replace any other hardcoded batch-size usage with dynamic batch sizes.
4. **Re-run Phase 3** for a few iterations (or a single epoch) to confirm the error is gone.
5. Update `TODO.md` step status.

## Dependent Files to be edited
- `notebooks/05_training.ipynb`
- (Possibly) `src/phase3_physics_labels/*` only if label ranges or shapes mismatch.

## Followup steps
- Run the notebook cell(s) for Phase 3 training.
- Ensure the saved checkpoints and plots are produced.

<ask_followup_question>
Please provide the exact error message/stack trace you are seeing when running `notebooks/05_training.ipynb` (Phase 1/2/3). Without the traceback, I can’t target the precise failing line.
</ask_followup_question>

