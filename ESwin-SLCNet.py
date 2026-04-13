#!/usr/bin/env python
# coding: utf-8

# In[18]:


import kagglehub
path = kagglehub.dataset_download("kmader/skin-cancer-mnist-ham10000")
print("Path to dataset files:", path)


# In[19]:


# import libraries

import os
import cv2
import timm
import torch
import random
import numpy as np
import pandas as pd

import torch.nn as nn
import torch.optim as optim

from tqdm import tqdm
from pathlib import Path

from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import *

import albumentations as A
from albumentations.pytorch import ToTensorV2

from torch.amp import GradScaler, autocast


# In[20]:


# dataset paths

META_PATH="/kaggle/input/datasets/kmader/skin-cancer-mnist-ham10000/HAM10000_metadata.csv"

IMG_DIR_1="/kaggle/input/datasets/kmader/skin-cancer-mnist-ham10000/HAM10000_images_part_1"

IMG_DIR_2="/kaggle/input/datasets/kmader/skin-cancer-mnist-ham10000/HAM10000_images_part_2"

WORK_DIR="/kaggle/working/"

Path(WORK_DIR).mkdir(exist_ok=True)


# In[21]:


# global configuration

CFG = {

"seed":42,

"epochs":20,

"batch_size":32,

"lr":0.0001,

"optimizer":"adam",

"model_backbone":"efficientnet_b4",

"transformer":"swin_base_patch4_window7_224",

"img_size":224,

"num_classes":7,

"device":"cuda" if torch.cuda.is_available() else "cpu",

"folds":5,

"freeze_epochs":3,

"hidden_activation":"relu",

"final_activation":"softmax",

"metrics":[
"accuracy",
"precision",
"recall",
"f1",
"roc_auc",
"aupr",
"confusion_matrix",
"classification_report"
]

}

random.seed(CFG["seed"])
np.random.seed(CFG["seed"])
torch.manual_seed(CFG["seed"])


# In[22]:


# load metadata and resolve image paths

df=pd.read_csv(META_PATH)

def get_path(img):

    p1=os.path.join(IMG_DIR_1,img+".jpg")
    p2=os.path.join(IMG_DIR_2,img+".jpg")

    return p1 if os.path.exists(p1) else p2

df["path"]=df["image_id"].apply(get_path)

print("dataset size:",len(df))


# In[23]:


# encode lesion classes

le=LabelEncoder()

df["label"]=le.fit_transform(df["dx"])

class_names=le.classes_


# In[24]:


# augmentation pipeline

train_tfms=A.Compose([

A.Resize(CFG["img_size"],CFG["img_size"]),

A.HorizontalFlip(p=0.5),
A.VerticalFlip(p=0.5),

A.Affine(scale=(0.9,1.1),rotate=(-30,30),translate_percent=0.1,p=0.5),

A.RandomBrightnessContrast(p=0.5),

A.ColorJitter(p=0.4),

A.Normalize(),

ToTensorV2()

])

valid_tfms=A.Compose([

A.Resize(CFG["img_size"],CFG["img_size"]),

A.Normalize(),

ToTensorV2()

])


# In[25]:


# dataset loader

class HAMDataset(Dataset):

    def __init__(self,df,tfms=None):

        self.df=df.reset_index(drop=True)
        self.tfms=tfms

    def __len__(self):

        return len(self.df)

    def __getitem__(self,idx):

        row=self.df.iloc[idx]

        img=cv2.imread(row.path)
        img=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)

        if self.tfms:
            img=self.tfms(image=img)["image"]

        label=row.label

        return img,label


# In[26]:


# weighted sampler

def get_sampler(labels):

    class_counts=np.bincount(labels)

    weights=1./class_counts

    sample_weights=weights[labels]

    sampler=WeightedRandomSampler(sample_weights,len(sample_weights))

    return sampler


# In[27]:


# efficientnet + swin hybrid model

class HybridModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.cnn=timm.create_model(
        CFG["model_backbone"],
        pretrained=True,
        num_classes=0
        )

        self.transformer=timm.create_model(
        CFG["transformer"],
        pretrained=True,
        num_classes=0
        )

        fusion_dim=self.cnn.num_features+self.transformer.num_features

        self.classifier=nn.Sequential(

        nn.Linear(fusion_dim,512),

        nn.ReLU(),

        nn.Dropout(0.3),

        nn.Linear(512,CFG["num_classes"])

        )

    def forward(self,x):

        cnn_feat=self.cnn(x)

        tr_feat=self.transformer(x)

        fused=torch.cat([cnn_feat,tr_feat],dim=1)

        logits=self.classifier(fused)

        probs=torch.softmax(logits,1)

        return logits,probs


# In[28]:


# freeze and unfreeze backbones

def freeze(model):

    for p in model.cnn.parameters():
        p.requires_grad=False

    for p in model.transformer.parameters():
        p.requires_grad=False


def unfreeze(model):

    for p in model.parameters():
        p.requires_grad=True


# In[29]:


# evaluation metrics function

def evaluate(y_true, y_pred, y_prob):

    acc = accuracy_score(y_true, y_pred)

    prec = precision_score(
        y_true,
        y_pred,
        average="macro"
    )

    rec = recall_score(
        y_true,
        y_pred,
        average="macro"
    )

    f1 = f1_score(
        y_true,
        y_pred,
        average="macro"
    )

    roc = roc_auc_score(
        y_true,
        y_prob,
        multi_class="ovr"
    )

    aupr = average_precision_score(
        np.eye(CFG["num_classes"])[y_true],
        y_prob
    )

    return acc, prec, rec, f1, roc, aupr


# In[30]:


# train single fold

def train_fold(fold,train_idx,val_idx):

    train_df=df.iloc[train_idx]

    val_df=df.iloc[val_idx]

    train_ds=HAMDataset(train_df,train_tfms)

    val_ds=HAMDataset(val_df,valid_tfms)

    sampler=get_sampler(train_df.label.values)

    train_loader=DataLoader(
    train_ds,
    batch_size=CFG["batch_size"],
    sampler=sampler,
    num_workers=4,
    pin_memory=True
    )

    val_loader=DataLoader(
    val_ds,
    batch_size=CFG["batch_size"],
    shuffle=False,
    num_workers=4,
    pin_memory=True
    )

    model=HybridModel().to(CFG["device"])

    freeze(model)

    optimizer=optim.Adam(model.parameters(),lr=CFG["lr"])

    scheduler=optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=CFG["epochs"])

    criterion=nn.CrossEntropyLoss()

    scaler=GradScaler()

    best_acc=0

    for epoch in range(CFG["epochs"]):

        model.train()

        if epoch==CFG["freeze_epochs"]:
            unfreeze(model)

        for imgs,labels in tqdm(train_loader):

            imgs=imgs.to(CFG["device"])
            labels=labels.to(CFG["device"])

            optimizer.zero_grad()

            with autocast("cuda"):

                logits,_=model(imgs)

                loss=criterion(logits,labels)

            scaler.scale(loss).backward()

            scaler.step(optimizer)

            scaler.update()

        scheduler.step()

        model.eval()

        y_true=[]
        y_pred=[]
        y_prob=[]

        with torch.no_grad():

            for imgs,labels in val_loader:

                imgs=imgs.to(CFG["device"])

                logits,probs=model(imgs)

                preds=probs.argmax(1).cpu().numpy()

                y_true.extend(labels.numpy())
                y_pred.extend(preds)
                y_prob.extend(probs.cpu().numpy())

        acc,prec,rec,f1,roc,aupr=evaluate(
        y_true,y_pred,np.array(y_prob)
        )

        print(f"fold {fold} epoch {epoch+1}/{CFG['epochs']} acc {acc:.4f}")

        if acc>best_acc:

            best_acc=acc

            torch.save(
            model.state_dict(),
            f"{WORK_DIR}/fold_{fold}.pth"
            )

    return best_acc


# In[31]:


# run 5 fold cross validation

skf=StratifiedKFold(
n_splits=CFG["folds"],
shuffle=True,
random_state=CFG["seed"]
)

scores=[]

for fold,(tr,va) in enumerate(skf.split(df,df.label)):

    score=train_fold(fold,tr,va)

    scores.append(score)

print("fold scores:",scores)

print("mean accuracy:",np.mean(scores))


# In[42]:


# compute total metrics across all folds

from sklearn.model_selection import StratifiedKFold

all_y_true=[]
all_y_pred=[]
all_y_prob=[]

skf=StratifiedKFold(
n_splits=CFG["folds"],
shuffle=True,
random_state=CFG["seed"]
)

for fold,(tr,va) in enumerate(skf.split(df,df.label)):

    val_df=df.iloc[va]

    val_ds=HAMDataset(val_df,valid_tfms)

    val_loader=DataLoader(
        val_ds,
        batch_size=CFG["batch_size"],
        shuffle=False,
        num_workers=4
    )

    model=HybridModel().to(CFG["device"])

    model.load_state_dict(
        torch.load(f"{WORK_DIR}/fold_{fold}.pth")
    )

    model.eval()

    with torch.no_grad():

        for imgs,labels in val_loader:

            imgs=imgs.to(CFG["device"])

            logits,probs=model(imgs)

            preds=probs.argmax(1).cpu().numpy()

            all_y_true.extend(labels.numpy())
            all_y_pred.extend(preds)
            all_y_prob.extend(probs.cpu().numpy())


# In[43]:


# compute final metrics

all_y_true=np.array(all_y_true)
all_y_pred=np.array(all_y_pred)
all_y_prob=np.array(all_y_prob)

accuracy=accuracy_score(all_y_true,all_y_pred)

precision=precision_score(all_y_true,all_y_pred,average="macro")

recall=recall_score(all_y_true,all_y_pred,average="macro")

f1=f1_score(all_y_true,all_y_pred,average="macro")

roc=roc_auc_score(all_y_true,all_y_prob,multi_class="ovr")

aupr=average_precision_score(
np.eye(CFG["num_classes"])[all_y_true],
all_y_prob
)

print("\nFinal Cross Validation Results\n")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC AUC   : {roc:.4f}")
print(f"AUPR      : {aupr:.4f}")


# In[44]:


# class wise accuracy

print("\nClass Wise Accuracy\n")

for i,name in enumerate(class_names):

    idx=np.where(all_y_true==i)[0]

    acc=(all_y_pred[idx]==i).sum()/len(idx)

    print(f"{name}: {acc:.4f}")


# In[45]:


# plotting libraries

import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("white")


# In[46]:


# confusion matrix for each fold

for fold,(tr,va) in enumerate(skf.split(df,df.label)):

    val_df=df.iloc[va]

    val_ds=HAMDataset(val_df,valid_tfms)

    val_loader=DataLoader(
        val_ds,
        batch_size=CFG["batch_size"],
        shuffle=False
    )

    model=HybridModel().to(CFG["device"])

    model.load_state_dict(
        torch.load(f"{WORK_DIR}/fold_{fold}.pth")
    )

    model.eval()

    y_true=[]
    y_pred=[]

    with torch.no_grad():

        for imgs,labels in val_loader:

            imgs=imgs.to(CFG["device"])

            logits,probs=model(imgs)

            preds=probs.argmax(1).cpu().numpy()

            y_true.extend(labels.numpy())
            y_pred.extend(preds)

    cm=confusion_matrix(y_true,y_pred)

    plt.figure(figsize=(7,6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title(f"Fold {fold}")
    plt.xlabel("Predicted")
    plt.ylabel("True")

    plt.show()


# In[37]:


# ROC curves per fold

for fold,(tr,va) in enumerate(skf.split(df,df.label)):

    val_df=df.iloc[va]

    val_ds=HAMDataset(val_df,valid_tfms)

    val_loader=DataLoader(
        val_ds,
        batch_size=CFG["batch_size"],
        shuffle=False
    )

    model=HybridModel().to(CFG["device"])

    model.load_state_dict(
        torch.load(f"{WORK_DIR}/fold_{fold}.pth")
    )

    model.eval()

    y_true=[]
    y_prob=[]

    with torch.no_grad():

        for imgs,labels in val_loader:

            imgs=imgs.to(CFG["device"])

            logits,probs=model(imgs)

            y_true.extend(labels.numpy())
            y_prob.extend(probs.cpu().numpy())

    y_true=np.array(y_true)
    y_prob=np.array(y_prob)

    y_true_bin=np.eye(CFG["num_classes"])[y_true]

    plt.figure(figsize=(7,6))

    for i in range(CFG["num_classes"]):

        fpr,tpr,_=roc_curve(y_true_bin[:,i],y_prob[:,i])

        auc_score=auc(fpr,tpr)

        plt.plot(fpr,tpr,label=f"{class_names[i]} AUC={auc_score:.3f}")

    plt.plot([0,1],[0,1],"k--",label="Random Classifier")

    plt.title(f"Fold {fold}")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.legend()

    plt.show()


# In[48]:


# precision recall curves

for fold,(tr,va) in enumerate(skf.split(df,df.label)):

    val_df=df.iloc[va]

    val_ds=HAMDataset(val_df,valid_tfms)

    val_loader=DataLoader(
        val_ds,
        batch_size=CFG["batch_size"],
        shuffle=False
    )

    model=HybridModel().to(CFG["device"])

    model.load_state_dict(
        torch.load(f"{WORK_DIR}/fold_{fold}.pth")
    )

    model.eval()

    y_true=[]
    y_prob=[]

    with torch.no_grad():

        for imgs,labels in val_loader:

            imgs=imgs.to(CFG["device"])

            logits,probs=model(imgs)

            y_true.extend(labels.numpy())
            y_prob.extend(probs.cpu().numpy())

    y_true=np.array(y_true)
    y_prob=np.array(y_prob)

    y_true_bin=np.eye(CFG["num_classes"])[y_true]

    plt.figure(figsize=(7,6))

    for i in range(CFG["num_classes"]):

        precision,recall,_=precision_recall_curve(
            y_true_bin[:,i],
            y_prob[:,i]
        )

        pr_auc=auc(recall,precision)

        plt.plot(recall,precision,label=f"{class_names[i]} AUPR={pr_auc:.3f}")

    plt.title(f"Fold {fold}")

    plt.xlabel("Recall")
    plt.ylabel("Precision")

    plt.legend()

    plt.show()


# In[39]:


# F1 score heatmap per class

f1_scores=f1_score(all_y_true,all_y_pred,average=None)

plt.figure(figsize=(8,4))

sns.heatmap(
    f1_scores.reshape(1,-1),
    annot=True,
    cmap="viridis",
    xticklabels=class_names,
    yticklabels=["F1"]
)

# plt.title("F1 Score per Class")

plt.show()


# In[40]:


# combined confusion matrix

cm=confusion_matrix(all_y_true,all_y_pred)

plt.figure(figsize=(7,6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

# plt.title("Combined Matrix")

plt.xlabel("Predicted")
plt.ylabel("True")

plt.show()


# In[41]:


# combined ROC curve

y_true_bin=np.eye(CFG["num_classes"])[all_y_true]

plt.figure(figsize=(7,6))

for i in range(CFG["num_classes"]):

    fpr,tpr,_=roc_curve(y_true_bin[:,i],all_y_prob[:,i])

    roc_score=auc(fpr,tpr)

    plt.plot(fpr,tpr,label=f"{class_names[i]} AUC={roc_score:.3f}")

plt.plot([0,1],[0,1],"k--")

# plt.title("Combined Curve")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.legend()

plt.show()


# In[69]:


import torch
import torch.nn.functional as F

class GradCAM:

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        target_layer.register_forward_hook(self.forward_hook)
        target_layer.register_full_backward_hook(self.backward_hook)

    def forward_hook(self, module, input, output):
        self.activations = output.detach()

    def backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, x, class_idx=None):

        logits, probs = self.model(x)

        if class_idx is None:
            class_idx = probs.argmax(dim=1).item()

        score = logits[:, class_idx]

        self.model.zero_grad()
        score.backward()

        gradients = self.gradients[0]
        activations = self.activations[0]

        weights = gradients.mean(dim=(1,2))

        cam = torch.zeros(activations.shape[1:], device=x.device)

        for i, w in enumerate(weights):
            cam += w * activations[i]

        cam = F.relu(cam)

        cam -= cam.min()
        cam /= cam.max() + 1e-8

        return cam.cpu().numpy()


# In[70]:


target_layer = model.cnn.conv_head

gradcam = GradCAM(model, target_layer)


# In[71]:


img, label = val_ds[0]

input_tensor = img.unsqueeze(0).to(CFG["device"])

cam = gradcam.generate(input_tensor)


# In[72]:


import cv2
import numpy as np
import matplotlib.pyplot as plt

mean = np.array([0.485,0.456,0.406])
std = np.array([0.229,0.224,0.225])

def visualize_gradcam(img, cam):

    img_np = img.permute(1,2,0).cpu().numpy()
    img_np = std * img_np + mean
    img_np = np.clip(img_np,0,1)

    cam = cv2.resize(cam,(img_np.shape[1],img_np.shape[0]))

    heatmap = cv2.applyColorMap(np.uint8(255*cam), cv2.COLORMAP_JET)
    heatmap = heatmap[:,:,::-1] / 255.0

    overlay = 0.7*img_np + 0.3*heatmap
    overlay = np.clip(overlay,0,1)

    return img_np, cam, overlay


# In[73]:


img_np, heatmap, overlay = visualize_gradcam(img, cam)

plt.figure(figsize=(15,5))

plt.subplot(1,3,1)
plt.imshow(img_np)
plt.title("Original")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(heatmap, cmap="jet")
plt.title("Grad-CAM Heatmap")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(overlay)
plt.title("Grad-CAM Overlay")
plt.axis("off")

plt.show()


# In[76]:


for i in range(40):

    img, label = val_ds[i]

    input_tensor = img.unsqueeze(0).to(CFG["device"])

    cam = gradcam.generate(input_tensor)

    img_np, heatmap, overlay = visualize_gradcam(img, cam)

    plt.figure(figsize=(12,4))

    # Original image
    plt.subplot(1,3,1)
    plt.imshow(img_np)
    plt.title("Original")
    plt.axis("off")

    # Grad-CAM heatmap
    plt.subplot(1,3,2)
    plt.imshow(heatmap, cmap="jet")
    plt.title("Heatmap")
    plt.axis("off")

    # Overlay result
    plt.subplot(1,3,3)
    plt.imshow(overlay)
    plt.title("Grad-CAM")
    plt.axis("off")

    plt.suptitle(f"Sample {i}")
    plt.show()


# In[78]:


from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.metrics import confusion_matrix
import numpy as np
import pandas as pd

num_classes = CFG["num_classes"]

rows = []

for i in range(num_classes):

    y_true_cls = (all_y_true == i).astype(int)
    y_pred_cls = (all_y_pred == i).astype(int)

    precision = precision_score(y_true_cls, y_pred_cls, zero_division=0)
    recall = recall_score(y_true_cls, y_pred_cls, zero_division=0)
    f1 = f1_score(y_true_cls, y_pred_cls, zero_division=0)

    cm = confusion_matrix(y_true_cls, y_pred_cls)
    acc = (cm[0,0] + cm[1,1]) / cm.sum()

    rocauc = roc_auc_score(y_true_cls, all_y_prob[:, i])
    aupr = average_precision_score(y_true_cls, all_y_prob[:, i])

    rows.append([
        class_names[i],
        acc,
        precision,
        recall,
        f1,
        rocauc,
        aupr
    ])

metrics_df = pd.DataFrame(
    rows,
    columns=[
        "Class",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC",
        "AUPR"
    ]
)

# round values for clean display
metrics_df = metrics_df.round(4)

print(metrics_df)


# In[ ]:




