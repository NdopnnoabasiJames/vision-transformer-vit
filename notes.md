

# Vision Transformer (ViT) — Quick Notes

## 1. Why Vision Transformers Exist
CNNs look at **small local regions** of an image using filters.

Example:

```
CNN view

[small patch] → feature
[small patch] → feature
[small patch] → feature
```

This works well for **edges and textures**, but it takes many layers for the model to understand relationships between objects that are far apart in an image.

Example:

Dog on the left | Ball on the right

A CNN needs many layers for information to travel across the image.

Transformers solve this using **self‑attention**, where every part of the image can directly look at every other part.

---

## 2. Turning an Image into Tokens

Transformers don't process images directly.

Instead, the image is split into **small patches**.

Example:

Image: 224 × 224  
Patch size: 16 × 16

```
Image grid

[ ][ ][ ][ ]
[ ][ ][ ][ ]
[ ][ ][ ][ ]
[ ][ ][ ][ ]
```

Each square = one **patch**.

Number of patches:

```
224 / 16 = 14
14 × 14 = 196 patches
```

Each patch becomes a **token**, similar to how words become tokens in language models.

---

## 3. Patch Embeddings

Each patch is converted into a **vector representation** so the transformer can process it.

Think of it like translating an image patch into a **numerical description**.

Example:

```
Patch image → embedding vector
```

---

## 4. CLS Token

A special token called **CLS** is added to the beginning of the sequence.

```
[CLS, patch1, patch2, patch3, ..., patch196]
```

Analogy:

Imagine 196 people each looking at a small part of an image.

The **CLS token is the team leader**.

Everyone tells the leader what they saw, and the leader makes the final decision about what the image contains.

The model uses the **CLS token output** for classification.

---

## 5. Positional Embeddings

Transformers don't naturally understand **where things are located**.

If we only give tokens:

```
patch1, patch2, patch3...
```

the model doesn't know where each patch came from in the image.

So we add **positional embeddings**.

```
patch embedding + position information
```

Example:

```
patch1 + position(top‑left)
patch50 + position(center)
patch196 + position(bottom‑right)
```

This tells the model the **spatial layout of the image**.

---

## 6. Full Vision Transformer Pipeline

```
Image
↓
Split into patches
↓
Patch embeddings
↓
Add positional embeddings
↓
Add CLS token
↓
Transformer encoder
↓
CLS token output
↓
Classification layer
↓
Predicted class
```

This allows the model to understand **global relationships across the entire image**.