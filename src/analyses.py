# -*- coding: utf-8 -*-
"""
Created on Sat Jul 15 13:15:14 2023

@author: lzq19
"""
# In[]
from building_blocks import *
import pandas as pd
import numpy as np
import torch
import einops
import shelve
import os
import sys
import pickle
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.textpath import TextToPath
from matplotlib.path import Path
from matplotlib.font_manager import FontProperties
from scipy.interpolate import interp1d
import torch.nn.functional as F
from sklearn.linear_model import LinearRegression
from sklearn.metrics.pairwise import cosine_distances
from sklearn.preprocessing import OneHotEncoder
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.image as mpimg
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import torch.optim as optim


from sklearn.preprocessing import LabelEncoder
from scipy.stats import chi2
CodePath = os.path.dirname(os.path.abspath(__file__))
FP = FontProperties(fname=os.path.join(os.path.dirname(CodePath),'Font Awesome 6 Free-Solid-900.otf'))
iconpath=os.path.join(os.path.dirname(CodePath),'pacmanicons')

# In[]
def downsample(group,interval=6):
    n_samples = len(group)
    n_downsampled = n_samples //interval
    remainder = n_samples % interval
    if n_downsampled == 0 and remainder > 0:
        return group.iloc[-1:]
    downsampled = group.iloc[interval-1 : interval * n_downsampled][::interval]
    if remainder > 0:
        last_sample = group.iloc[-1:]
        downsampled = pd.concat([downsampled, last_sample])
    return downsampled

def map2wall(inp):
    return np.array([x in ['-','|'] for x in inp]).reshape(36,28)
def map2bean(inp):
    return np.array([x=='.' for x in inp]).reshape(36,28)
def map2energizer(inp):
    return np.array([x=='o' for x in inp]).reshape(36,28)    
def map2fruit(inp):
    return np.array([[1,2,3,4,5][['A','C','M','O','S'].index(x)] if x in ['A','C','M','O','S'] else 0 for x in inp]).reshape(36,28)

def df2ghost(pos,scared):
    # chase=1, scare=4, flash=5, eaten=3, scatter=2
    # -> chase & scatter=1, eaten=2, scare=3, flash=4
    # ghost = np.zeros((36,28,len(pos)))   
    ghost_=[]
    for i,(j1,j2) in enumerate(zip(pos,scared)):
        ghost = np.zeros((36,28))  
        if j1[0] in range(1,29):
            if j2 in [2,1]:
                ghost[j1[1]-1,j1[0]-1]=1 # ghost=1 if it appears normal
            else:
                ghost[j1[1]-1,j1[0]-1]=j2-1 # ghost = mode num-1 (range from 2 to 4) if it its not normal
        ghost_.append(np.eye(5)[ghost.astype(int)][:,:,1:])
    return np.concatenate(ghost_,axis=2)

def df2pacman(pos):
    pos = eval(pos)
    pacman = np.zeros((36,28)) 
    if pos[0] in range(1,29):
        pacman[pos[1]-1,pos[0]-1]=1
    return pacman
    
def convert_data(df):
    walls = np.array(df.Map.apply(map2wall).tolist())
    beans = np.array(df.Map.apply(map2bean).tolist())
    energizer = np.array(df.Map.apply(map2energizer).tolist())
    fruit = np.array(df.Map.apply(map2fruit).tolist())
    fruit_ = np.eye(6)[fruit][:,:,:,1:]
    pacman = np.array(df.pacmanPos.apply(df2pacman).tolist())
    
    g_pos = [(eval(x),eval(y)) for (x,y) in zip(df.ghost1Pos,df.ghost2Pos)]
    g_scared = [(x,y) for (x,y) in zip(df.ifscared1,df.ifscared2)]
    ghost=[]
    for i in range(len(g_pos)):
        ghost.append(df2ghost(g_pos[i],g_scared[i]))
    ghost = np.array(ghost)   
    r_feats = np.stack((beans,energizer,fruit),axis=1)
    r1 = ((r_feats[1:,:,:,:].sum(-1).sum(-1)-r_feats[:-1,:,:,:].sum(-1).sum(-1)))
    r = -r1*(r1<0)
    r = r[:,0]+r[:,1]*2+(r[:,2]+2)*(r[:,2]>0)
    n_eaten = (ghost[:,:,:,range(1,ghost.shape[-1],4)]).sum(-1).sum(-1).sum(-1)
    r2 = (n_eaten[:-1]-n_eaten[1:]>0)*1
    R = np.stack((r,r2),axis=1)
    reward = np.insert(R,0,0,axis=0)
    
    action = np.array([[1,2,3,4][['left','right','up','down'].index(x)] 
              if x in ['left','right','up','down'] else 0 for x in df.JoyStick])
    
    
    board_feature = np.concatenate((walls[...,np.newaxis],beans[...,np.newaxis],
                                    energizer[...,np.newaxis],fruit_,ghost,pacman[...,np.newaxis]),axis=3)
    # board_feature = einops.rearrange(board_feature,'c b h w -> b c h w')
    # 0 wall, 1 bean, 2 energizer, 3 fruit1, 4 fruit2, 5 fruit3, 6 fruit4, 7 fruit5, 
    # 8 g1 normal, 9 g1 eaten, 10 g1 scared, 11 g1 flash, 12 g2 normal, 13 g2 eaten, 14 g2 scared, 15 g2 flash,
    # 16 pacman
    return board_feature, reward, action

def get_batch(board_feature,reward,action,indices,device,seq_length=20,mode='voc'):

    observation = np.stack([board_feature[i:i+seq_length,:,:,:] for i in indices], axis=0)
    if mode=='label':
        observation = format_processor(observation,device).int()
    elif mode=='voc':
        observation = format_processor(label2voc(observation),device)
    
    rew = np.stack([reward[i:i+seq_length,:] for i in indices], axis=0)
    rew = format_processor(rew,device).int()
    act = np.stack([action[i:i+seq_length] for i in indices], axis=0)
    act = format_processor(act,device).int()
    return observation, rew, act

        
def emb2label(x):
    inp = x.detach().numpy()
    props_l = np.argmax(inp[...,:props_class],axis=-1)
    chara_l = np.argmax(inp[...,props_class:],axis=-1)
    label = np.stack((props_l,chara_l),axis=-1)
    return label

def label2voc(x,tensor=False,device='cpu'):
    if tensor==False:
        return (np.concatenate((voc_props[x[...,0]],voc_chara[x[...,1]]),axis=-1))
    else:
        return (torch.cat((torch.Tensor(voc_props).to(device)[x[...,0].long()],torch.Tensor(voc_chara).to(device)[x[...,1].long()]),axis=-1))

def emb2voc(x):
    label = emb2label(x)
    return label2voc(label)

def format_processor(data, device, dtype=torch.float32, non_blocking=True):
    if isinstance(data, np.ndarray):
        if any(stride < 0 for stride in data.strides):
            data = np.ascontiguousarray(data)
        tensor = torch.from_numpy(data)
    elif torch.is_tensor(data):
        tensor = data
    else:
        tensor = torch.as_tensor(data)

    if dtype is not None:
        tensor = tensor.to(dtype=dtype)

    return tensor.to(device=device, non_blocking=non_blocking)

def reshape4loss(batch,mode):
    if mode=='pred':
        return einops.rearrange(batch,'B T H W c -> (B T H W) c')
    elif mode=='tar':
        return einops.rearrange(batch,'B T H W -> (B T H W)')

    
class kl_weight():
    def __init__(self,k=1,b=1):
        self.k=k
        self.b=b
    def __call__(self,epoch):
        # kld annealing
        return 1/(1+np.exp(-self.k*epoch+self.b))

def interleave_alongaxis1(a,b):
    c = np.empty((a.shape[0],a.shape[1]*2), dtype=a.dtype)
    c[:,0::2] = a
    c[:,1::2] = b            
    return c
    
def sincos_pe(i,dim,seq_length=0):
    i_ = np.array(range(i,i+seq_length)).reshape(-1,1)/10000**(np.array(range(dim//2))/dim).reshape(1,-1)
    return interleave_alongaxis1(np.sin(i_),np.cos(i_))

def get_FR_batch(FR, indices, device, seq_length=20):
    FR = np.stack([FR[i:i+seq_length,:] for i in indices], axis=0)
    FR = format_processor(FR,device).float()
    return FR

def get_FR_batch_fromtensor(FR, indices, device, seq_length=20):
    FR = torch.stack([FR[i:i+seq_length,:] for i in indices], axis=0)
    FR = FR.to(device).float()
    return FR
            
class StopTrainingException(Exception):
    pass     

def save_model(path,configs,state_dict):
    p = os.path.split(path)[0]
    if not os.path.exists(p):
        os.makedirs(p)
    with open(path, 'wb') as f:
        pickle.dump([state_dict,configs],f)   
# In[]
import itertools
voc_staticitems = list(range(9))
voc_ghost1 = list(range(5))
voc_ghost2 = list(range(5))
voc_pacman = list(range(2))
combinations = list(itertools.product(voc_staticitems, voc_ghost1, voc_ghost2,voc_pacman))
combinations = [x for x in combinations if not (  (x[0]==1) & (((x[1] == 4 )|(x[2] == 4)) | (x[3]==1))  )]
#                                                   wall         ghost1 & ghost2 flashing    pacman        
com = np.array(combinations)

voc =np.concatenate( (np.eye(9)[com[:,0]][:,1:],np.eye(5)[com[:,1]][:,1:],np.eye(5)[com[:,2]][:,1:],np.eye(2)[com[:,3]][:,1:]), axis=1 )
vocabulary_ = torch.tensor(voc)

voc_props = np.unique(voc[:,:8],axis=0)
voc_chara = np.unique(voc[:,8:],axis=0)
props_class = voc_props.shape[0]
chara_class = voc_chara.shape[0]
v1 = torch.tensor(voc_props)
v2 = torch.tensor(voc_chara)
# In[]
def loaddata(i,DataPath, boarddata_path):
    p =os.path.join(DataPath, boarddata_path)
    files = os.listdir(p)
    with open(os.path.join(p, files[i]), 'rb') as f:
        tiles, actions, ind = pickle.load(f)  
    tiles_cat = np.array([x[0] for x in tiles])
    # import ipdb;ipdb.set_trace()
    B,T,H,W,C = tiles_cat.shape
    x_flat = torch.tensor(tiles_cat.reshape(-1,tiles_cat.shape[-1]))
    props_indices = torch.where(torch.all(v1 == x_flat[:, None, :8], dim=2))[1]
    chara_indices = torch.where(torch.all(v2 == x_flat[:, None, 8:], dim=2))[1]
    del x_flat
    game_info = np.stack((props_indices.reshape(B,T,H,W),chara_indices.reshape(B,T,H,W)),axis=-1)
    
    return game_info, actions, ind

# In[]
def find_unique_rows(input_2darray):
    unique_vectors, indices = np.unique(input_2darray, axis=0, return_inverse=True)
    return unique_vectors, indices

# def one_hot_encode_tile_states(game_info):
#     s,t,h,w,d = game_info.shape
#     g = einops.rearrange(game_info,'s t h w d->(s h w) (t d)') 
#     v,i = find_unique_rows(g)
#     encoder = OneHotEncoder(categories='auto')
#     encoder.fit(i.reshape(-1, 1))
#     one_hot_encoded = encoder.transform(i.reshape(-1, 1)).toarray()
#     one_hot_encoded = einops.rearrange(one_hot_encoded,'(s h w) c->s h w c',s=s,h=h,w=w) 
#     return one_hot_encoded, encoder

def fit_one_hot_encoder(unique_states):
    encoder = OneHotEncoder(categories='auto')
    v,i = find_unique_rows(unique_states)
    encoder.fit(i.reshape(-1, 1))
    return encoder
    
def turn_states_into_indices(g, unique_states):
    indices = []
    row_map = {tuple(row): idx for idx, row in enumerate(unique_states)}
    # Iterate over each row in B
    for row in g:
        # Convert the row to a tuple and get the index from the row_map
        row_idx = row_map.get(tuple(row))
        indices.append(row_idx)
    indices_array = np.array(indices)
    return indices_array
    
def indices_encode_tile_states(game_info,unique_states):
    s,t,h,w,d = game_info.shape
    g = einops.rearrange(game_info,'s t h w d->(s h w) (t d)') 
    i = turn_states_into_indices(g, unique_states)
    i = einops.rearrange(i,'(s h w)->s h w',s=s,h=h,w=w) 
    return i

def one_hot_encode_tile_states(game_info,encoder,unique_states):
    s,t,h,w,d = game_info.shape
    g = einops.rearrange(game_info,'s t h w d->(s h w) (t d)') 
    i = turn_states_into_indices(g, unique_states)
    one_hot_encoded = encoder.transform(i.reshape(-1, 1)).toarray()
    one_hot_encoded = einops.rearrange(one_hot_encoded,'(s h w) c->s h w c',s=s,h=h,w=w) 
    return one_hot_encoded

def extract_all_states(configs):
    u = []
    for i_dataset in configs['train_files']:
        print(i_dataset)
        game_info,action,inds = loaddata(i_dataset,configs['DataPath'],configs['boarddata_path'])
        s,t,h,w,d = game_info.shape
        g = einops.rearrange(game_info,'s t h w d->(s h w) (t d)') 
        v,i = find_unique_rows(g)
        u.append(v)
    unique_states, _ = find_unique_rows(np.vstack(u))
    return unique_states

class logger():
    def __init__(self,log_items):
        for i in log_items:
            setattr(self,i,[])
            
    def update(self,keys,values):
        for k,v in zip(keys,values):
            l = getattr(self,k)
            l.append(v)
            setattr(self,k,l)
# In[]
# num_epochs = 200
SYMBOLS = dict(
    ghost="\uf6e2",
    circle="\uf111",
    cat="\uf6be",
    eye="\uf06e",
    monkey="\uf6fb",
    fix="\uf648",
    apple="\uf5d1",
    moon="\uf186",
    pacman="\ue125",
    quote_left="\uf10d",
    infinity="\uf534",
    stroopwafel='\uf551',
    pizza_slice='\uf818',
    diagram_project='\uf542',
    bowling_ball="\uf436",
    basketball="\uf434",
    circle_chevron_left="\uf137",
    left="\uf060",
    right="\uf061",
    down="\uf063",
    up="\uf062"
    )

def get_marker(symbol):
    v, codes = TextToPath().get_text_path(FP, symbol)
    v = np.array(v)
    mean = np.mean([np.max(v, axis=0), np.min(v, axis=0)], axis=0)
    return Path(v - mean, codes, closed=False)  

def gm(symbol):
    tp = TextToPath()
    v, codes = tp.get_text_path(FP, symbol)
    v = np.array(v)
    mean = np.mean([np.max(v, axis=0), np.min(v, axis=0)], axis=0)
    return Path(v - mean, codes, closed=False)  

def mat2scatters(mat,ax,marker,s=250,color=[0,0,0],edgecolor=None,continuous=False,alpha=1,max_value=None):
    if continuous==False:
        y, x = np.where(mat==1)
        ax.scatter(x+0.5,y+0.5,marker=marker,color=color,s=s,edgecolor=edgecolor,alpha=alpha)
    elif continuous==True:
        if np.any(mat!=0):
            value = mat[mat!=0]/max_value
            y, x = np.where(mat!=0)
            ax.scatter(x+0.5,y+0.5,marker=marker,color=color,s=s,edgecolor=edgecolor,alpha=[np.array(alpha)*x for x in value])
    
def render_board_old(src,title=None,hold_on=False,ax=None,f=None, intensity=1,plot_wall=True,continuous=False,mapalpha=1,
                 bean_color=[1,1,1],max_value=None,wallcolor=None,tilecolor=None,markersize=1,linecolor=[1,1,1]):
    ms = markersize
    if ax is None:
        f, ax = plt.subplots(figsize=(src.shape[1]*0.3,src.shape[0]*0.3))
    if plot_wall:
        if wallcolor is not None and tilecolor is not None:
            sns.heatmap(1-src[...,0], ax=ax,linewidth=1,linecolor=linecolor, annot=False, cbar=False,cmap=[wallcolor,tilecolor],alpha=mapalpha)
        else:
            sns.heatmap(1-src[...,0], ax=ax,linewidth=1, annot=False, cbar=False,cmap="YlGnBu",alpha=mapalpha)
    # import ipdb;ipdb.set_trace()
    if max_value is None:
        max_value = src[...,1:].max()
    mat2scatters(src[...,1], ax, get_marker(SYMBOLS['circle']),s=20*ms,color=bean_color,alpha=intensity,continuous=continuous,max_value=max_value)
    mat2scatters(src[...,2], ax, get_marker(SYMBOLS['circle']),s=90*ms,color=bean_color,alpha=intensity,continuous=continuous,max_value=max_value)
    mat2scatters(src[...,3], ax, get_marker(SYMBOLS['diagram_project']),color=[1,.3,0],s=180*ms,alpha=intensity,continuous=continuous,max_value=max_value)
    mat2scatters(src[...,4], ax, get_marker(SYMBOLS['apple']),color=[1,.3,0],s=180*ms,alpha=intensity,continuous=continuous,max_value=max_value)
    mat2scatters(src[...,5], ax, get_marker(SYMBOLS['pizza_slice']),color=[1,.3,0],s=180*ms,alpha=intensity,continuous=continuous,max_value=max_value)
    mat2scatters(src[...,6], ax, get_marker(SYMBOLS['basketball']),color=[0.4,.7,0],s=180*ms,alpha=intensity,continuous=continuous,max_value=max_value)
    mat2scatters(src[...,7], ax, get_marker(SYMBOLS['bowling_ball']),color=[1,.6,0],s=180*ms,alpha=intensity,continuous=continuous,max_value=max_value)
    
    mat2scatters(src[...,8], ax, get_marker(SYMBOLS['ghost']),color=[0.8,0.0,0],s=300*ms,edgecolor=[1,1,1],alpha=intensity,continuous=continuous,max_value=max_value)
    mat2scatters(src[...,9], ax, get_marker(SYMBOLS['quote_left']),color=[0.,0.5,0.8],s=70*ms,alpha=intensity,continuous=continuous,max_value=max_value)
    mat2scatters(src[...,10], ax, get_marker(SYMBOLS['ghost']),color=[0.,0.5,0.8],s=300*ms,edgecolor=[1,1,1],alpha=intensity,continuous=continuous,max_value=max_value)
    mat2scatters(src[...,11], ax, get_marker(SYMBOLS['ghost']),color=[1,1,1],edgecolor=[0.,0.5,0.8],s=300*ms,alpha=intensity,continuous=continuous,max_value=max_value)
    
    mat2scatters(src[...,12], ax, get_marker(SYMBOLS['ghost']),color=[0.9,0.7,0],s=300*ms,edgecolor=[1,1,1],alpha=intensity,continuous=continuous,max_value=max_value)
    mat2scatters(src[...,13], ax, get_marker(SYMBOLS['quote_left']),color=[0.,0.5,0.8],s=70*ms,alpha=intensity,continuous=continuous,max_value=max_value)
    mat2scatters(src[...,14], ax, get_marker(SYMBOLS['ghost']),color=[0.,0.5,0.8],s=300*ms,edgecolor=[1,1,1],alpha=intensity,continuous=continuous,max_value=max_value)
    mat2scatters(src[...,15], ax, get_marker(SYMBOLS['ghost']),color=[1,1,1],edgecolor=[0.,0.5,0.8],s=300*ms,alpha=intensity,continuous=continuous,max_value=max_value)
    
    mat2scatters(src[...,16], ax, get_marker(SYMBOLS['moon']),s=250*ms,color=[0.8,0.75,0],alpha=intensity,continuous=continuous,max_value=max_value)
    if title is not None:
        plt.title(title)
    if hold_on==False:
        plt.show()
    return f,ax

def layicon(mat,ax,name,s=0.01,color=[0,0,0],edgecolor=None,continuous=False,alpha=1,max_value=None):
    image = mpimg.imread(os.path.join(iconpath, name +'.png'))

    if continuous==False:
        y, x = np.where(mat==1)
        image[...,3] = image[...,3]*alpha
        for yi,xi in zip(y,x):
            imagebox = OffsetImage(image, zoom=s)
            ab = AnnotationBbox(imagebox, (xi+.5, yi+.5), frameon=False)
            ax.add_artist(ab)
    elif continuous==True:
        if np.any(mat!=0):
            value = mat[mat!=0]/max_value

            y, x = np.where(mat!=0)
            for yi,xi,v in zip(y,x,value):
                img = image.copy()
                img[...,3] = img[...,3]*alpha*v
                imagebox = OffsetImage(img, zoom=s)
                ab = AnnotationBbox(imagebox, (xi+.5, yi+.5), frameon=False)
                ax.add_artist(ab)


def render_board(src,title=None,hold_on=False,ax=None,f=None, intensity=1,plot_wall=True,continuous=False,mapalpha=1,
                 max_value=None,tilecolor=[.4,.6,.7],wallcolor=[.2,.2,.3],markersize=1,linecolor=[0,0,0]):
    ms = markersize
    # ax=None 
    if ax is None:
        f, ax = plt.subplots(figsize=(src.shape[1]*0.3,src.shape[0]*0.3))
    if plot_wall:
        if wallcolor is not None and tilecolor is not None:
            sns.heatmap(1-src[...,0], ax=ax,linewidth=1,linecolor=linecolor, annot=False, cbar=False,cmap=[wallcolor,tilecolor],alpha=mapalpha)
        else:
            sns.heatmap(1-src[...,0], ax=ax,linewidth=1, annot=False, cbar=False,cmap="YlGnBu",alpha=mapalpha)
    # import ipdb;ipdb.set_trace()
    if max_value is None:
        max_value = src[...,1:].max()
    
    # for i in range(1,8):
    #     for j in [8,10,11,12,14,15]:
    #         src[src[...,j]==1,i]=0
    
    layicon(src[...,1], ax, 'dot',s=0.0085*ms,alpha=intensity,continuous=continuous,max_value=max_value)
    layicon(src[...,2], ax, 'energizer',s=0.025*ms,alpha=intensity,continuous=continuous,max_value=max_value)
    layicon(src[...,3], ax, 'apple',s=0.006*ms,alpha=intensity,continuous=continuous,max_value=max_value)
    layicon(src[...,4], ax, 'cherry',s=0.006*ms,alpha=intensity,continuous=continuous,max_value=max_value)
    layicon(src[...,5], ax, 'melon',s=0.006*ms,alpha=intensity,continuous=continuous,max_value=max_value)
    layicon(src[...,6], ax, 'orange',s=0.006*ms,alpha=intensity,continuous=continuous,max_value=max_value)
    layicon(src[...,7], ax, 'strawberry',s=0.006*ms,alpha=intensity,continuous=continuous,max_value=max_value)
    layicon(src[...,8], ax, 'ghost1',s=0.006*ms,alpha=intensity,continuous=continuous,max_value=max_value)
    layicon(src[...,9], ax, 'eyes1',s=0.006*ms,alpha=intensity,continuous=continuous,max_value=max_value)
    layicon(src[...,10], ax, 'scaredghost1',s=0.006*ms,alpha=intensity,continuous=continuous,max_value=max_value)
    layicon(src[...,11], ax, 'flashghost1',s=0.006*ms,alpha=intensity,continuous=continuous,max_value=max_value)
    layicon(src[...,12], ax, 'ghost2',s=0.006*ms,alpha=intensity,continuous=continuous,max_value=max_value)
    layicon(src[...,13], ax, 'eyes2',s=0.006*ms,alpha=intensity,continuous=continuous,max_value=max_value)
    layicon(src[...,14], ax, 'scaredghost2',s=0.006*ms,alpha=intensity,continuous=continuous,max_value=max_value)
    layicon(src[...,15], ax, 'flashghost2',s=0.006*ms,alpha=intensity,continuous=continuous,max_value=max_value)
    
    layicon(src[...,16], ax, 'pacman',s=0.006*ms,alpha=intensity,continuous=continuous,max_value=max_value)

    if title is not None:
        plt.title(title)
    if hold_on==False:
        plt.show()
    return f,ax
    
# def render_board(src,title=None,hold_on=False,ax=None,f=None, intensity=1,plot_wall=True):
#     if ax is None:
#         f, ax = plt.subplots(figsize=(src.shape[1]*0.3,src.shape[0]*0.3))
#     if plot_wall:
#         sns.heatmap(1-src[...,0], ax=ax,linewidth=1, annot=False, cbar=False,cmap="YlGnBu")
#     mat2scatters(src[...,1], ax, get_marker(SYMBOLS['circle']),s=20,color=[1,1,1],alpha=intensity)
#     mat2scatters(src[...,2], ax, get_marker(SYMBOLS['circle']),s=90,color=[1,1,1],alpha=intensity)
#     mat2scatters(src[...,3], ax, get_marker(SYMBOLS['diagram_project']),color=[1,.3,0],s=180,alpha=intensity)
#     mat2scatters(src[...,4], ax, get_marker(SYMBOLS['apple']),color=[1,.3,0],s=180,alpha=intensity)
#     mat2scatters(src[...,5], ax, get_marker(SYMBOLS['pizza_slice']),color=[1,.3,0],s=180,alpha=intensity)
#     mat2scatters(src[...,6], ax, get_marker(SYMBOLS['basketball']),color=[0.4,.7,0],s=180,alpha=intensity)
#     mat2scatters(src[...,7], ax, get_marker(SYMBOLS['bowling_ball']),color=[1,.6,0],s=180,alpha=intensity)
    
#     mat2scatters(src[...,8], ax, get_marker(SYMBOLS['ghost']),color=[0.8,0.0,0],s=300,edgecolor=[1,1,1],alpha=intensity)
#     mat2scatters(src[...,9], ax, get_marker(SYMBOLS['quote_left']),color=[0.,0.5,0.8],s=70,alpha=intensity)
#     mat2scatters(src[...,10], ax, get_marker(SYMBOLS['ghost']),color=[0.,0.5,0.8],s=300,edgecolor=[1,1,1],alpha=intensity)
#     mat2scatters(src[...,11], ax, get_marker(SYMBOLS['ghost']),color=[1,1,1],edgecolor=[0.,0.5,0.8],s=300,alpha=intensity)
    
#     mat2scatters(src[...,12], ax, get_marker(SYMBOLS['ghost']),color=[0.9,0.7,0],s=300,edgecolor=[1,1,1],alpha=intensity)
#     mat2scatters(src[...,13], ax, get_marker(SYMBOLS['quote_left']),color=[0.,0.5,0.8],s=70,alpha=intensity)
#     mat2scatters(src[...,14], ax, get_marker(SYMBOLS['ghost']),color=[0.,0.5,0.8],s=300,edgecolor=[1,1,1],alpha=intensity)
#     mat2scatters(src[...,15], ax, get_marker(SYMBOLS['ghost']),color=[1,1,1],edgecolor=[0.,0.5,0.8],s=300,alpha=intensity)
    
#     mat2scatters(src[...,16], ax, get_marker(SYMBOLS['moon']),s=250,color=[0.8,0.75,0],alpha=intensity)
#     if title is not None:
#         plt.title(title)
#     if hold_on==False:
#         plt.show()
#     return f,ax

def render_2frame_seq(src_seq,plot_wall=True,title=None,hold_on=False,ax=None,f=None,mapalpha=1,
                      wallcolor=None,tilecolor=None,markersize=1,r=0.3,continuous=False,linecolor=[0,0,0]):
    if ax is None:
        f, ax = plt.subplots(figsize=(src_seq.shape[1]*r,src_seq.shape[0]*r))
    
    src_seq = src_seq.copy()
    for i in np.concatenate((range(1,8),range(18,25))):
        for j in [8,10,11,12,14,15]:
            src_seq[src_seq[...,j]>0,i]=0
                
    src = src_seq[...,:17]
    f, ax = render_board(src,title=title,hold_on=True,ax=ax,f=f,intensity=0.5,plot_wall=plot_wall,
                 mapalpha=mapalpha,wallcolor=wallcolor,tilecolor=tilecolor,markersize=markersize,continuous=continuous,linecolor=linecolor)
    src = src_seq[...,17:]
    f, ax = render_board(src,title=title,hold_on=hold_on,ax=ax,f=f,intensity=1,plot_wall=False,
                 mapalpha=mapalpha,wallcolor=wallcolor,tilecolor=tilecolor,markersize=markersize,continuous=continuous,linecolor=linecolor)
    return f,ax

def overlay_attn_old(src,a,title=None,hold_on=False,markersize=1):
    ms = markersize
    f, ax = plt.subplots(figsize=(src.shape[1]*0.3,src.shape[0]*0.3))
    
    sns.heatmap(1-src[...,0], ax=ax,linewidth=1, annot=False, cbar=False,cmap="YlGnBu")
    mat2scatters(src[...,1], ax, get_marker(SYMBOLS['circle']),s=20*ms,color=[1,1,1])
    mat2scatters(src[...,2], ax, get_marker(SYMBOLS['circle']),s=90*ms,color=[1,1,1])
    mat2scatters(src[...,3], ax, get_marker(SYMBOLS['diagram_project']),color=[1,.3,0],s=180*ms)
    mat2scatters(src[...,4], ax, get_marker(SYMBOLS['apple']),color=[1,.3,0],s=180*ms)
    mat2scatters(src[...,5], ax, get_marker(SYMBOLS['pizza_slice']),color=[1,.3,0],s=180*ms)
    mat2scatters(src[...,6], ax, get_marker(SYMBOLS['basketball']),color=[0.4,.7,0],s=180*ms)
    mat2scatters(src[...,7], ax, get_marker(SYMBOLS['bowling_ball']),color=[1,.6,0],s=180*ms)
    
    mat2scatters(src[...,8], ax, get_marker(SYMBOLS['ghost']),color=[0.8,0.0,0],s=300*ms,edgecolor=[1,1,1])
    mat2scatters(src[...,9], ax, get_marker(SYMBOLS['quote_left']),color=[0.,0.5,0.8],s=70*ms)
    mat2scatters(src[...,10], ax, get_marker(SYMBOLS['ghost']),color=[0.,0.5,0.8],s=300*ms,edgecolor=[1,1,1])
    mat2scatters(src[...,11], ax, get_marker(SYMBOLS['ghost']),color=[1,1,1],edgecolor=[0.,0.5,0.8],s=300*ms)
    
    mat2scatters(src[...,12], ax, get_marker(SYMBOLS['ghost']),color=[0.9,0.7,0],s=300*ms,edgecolor=[1,1,1])
    mat2scatters(src[...,13], ax, get_marker(SYMBOLS['quote_left']),color=[0.,0.5,0.8],s=70*ms)
    mat2scatters(src[...,14], ax, get_marker(SYMBOLS['ghost']),color=[0.,0.5,0.8],s=300*ms,edgecolor=[1,1,1])
    mat2scatters(src[...,15], ax, get_marker(SYMBOLS['ghost']),color=[1,1,1],edgecolor=[0.,0.5,0.8],s=300*ms)
    
    mat2scatters(src[...,16], ax, get_marker(SYMBOLS['moon']),s=250*ms,color=[0.8,0.75,0])
    if title is not None:
        plt.title(title)
        
    # normed_a = (a - a.min()) / (a.max() - a.min())
    alpha_colormap = LinearSegmentedColormap.from_list(
    name='custom_alpha_cmap',
    colors=[(0, 0, 0, 1-alpha*0.1) for alpha in range(0,11)],
    N=a.size)
    sns.heatmap(a, cmap=alpha_colormap, cbar=False)
    if hold_on==False:
        plt.show()

def overlay_attn(src,a,title=None,hold_on=False,markersize=1):
    ms = markersize
    f, ax = plt.subplots(figsize=(src.shape[1]*0.3,src.shape[0]*0.3))
    sns.heatmap(1-src[...,0], ax=ax,linewidth=1, annot=False, cbar=False,cmap="YlGnBu")

    layicon(src[...,1], ax, 'dot',s=0.008*ms)
    layicon(src[...,2], ax, 'energizer',s=0.022*ms)
    layicon(src[...,3], ax, 'apple',s=0.005*ms)
    layicon(src[...,4], ax, 'cherry',s=0.005*ms)
    layicon(src[...,5], ax, 'melon',s=0.005*ms)
    layicon(src[...,6], ax, 'orange',s=0.005*ms)
    layicon(src[...,7], ax, 'strawberry',s=0.005*ms)
    layicon(src[...,8], ax, 'ghost1',s=0.005*ms)
    layicon(src[...,9], ax, 'eyes1',s=0.005*ms)
    layicon(src[...,10], ax, 'scaredghost1',s=0.005*ms)
    layicon(src[...,11], ax, 'flashghost1',s=0.005*ms)
    layicon(src[...,12], ax, 'ghost2',s=0.005*ms)
    layicon(src[...,13], ax, 'eyes2',s=0.005*ms)
    layicon(src[...,14], ax, 'scaredghost2',s=0.005*ms)
    layicon(src[...,15], ax, 'flashghost2',s=0.005*ms)
    if title is not None:
        plt.title(title)
        
    # normed_a = (a - a.min()) / (a.max() - a.min())
    alpha_colormap = LinearSegmentedColormap.from_list(
    name='custom_alpha_cmap',
    colors=[(0, 0, 0, 1-alpha*0.1) for alpha in range(0,11)],
    N=a.size)
    sns.heatmap(a, cmap=alpha_colormap, cbar=False)
    if hold_on==False:
        plt.show()

def overlay_attn_on_seq_old(src_seq,a,title=None,hold_on=False,markersize=1,tilecolor=[.4,.6,.7],wallcolor=[.2,.2,.3]):
    render_2frame_seq(src_seq,title=title,hold_on=True,markersize=markersize,tilecolor=tilecolor,wallcolor=wallcolor)
    # normed_a = (a - a.min()) / (a.max() - a.min())
    alpha_colormap = LinearSegmentedColormap.from_list(
    name='custom_alpha_cmap',
    colors=[(0, 0, 0, 1-alpha*0.1) for alpha in range(0,11)],
    N=a.size)
    sns.heatmap(a, cmap=alpha_colormap, cbar=False)
    if hold_on==False:
        plt.show()
    
def overlay_attn_on_seq(src_seq,a,title=None,hold_on=False,markersize=1,tilecolor=[.4,.6,.7],wallcolor=[.2,.2,.3]):
    render_2frame_seq(src_seq,title=title,hold_on=True,markersize=markersize,tilecolor=tilecolor,wallcolor=wallcolor)
    # normed_a = (a - a.min()) / (a.max() - a.min())
    alpha_colormap = LinearSegmentedColormap.from_list(
    name='custom_alpha_cmap',
    colors=[(0, 0, 0, 1-alpha*0.1) for alpha in range(0,11)],
    N=a.size)
    sns.heatmap(a, cmap=alpha_colormap, cbar=False)
    if hold_on==False:
        plt.show()
        
def visualize(src,pred):
    render_board(src)
    render_board(pred)

def deformat(x):
    if type(x)==torch.Tensor:
        return x.cpu().detach().numpy()
    elif type(x)==tuple or type(x)==list:
        return [deformat(x_) for x_ in x]
    else:
        return x

def test(model,test_idx,test_data,configs):
    idx = test_idx
    np.random.shuffle(idx)
    obs_test,rew_test,act_test = get_batch(test_data[0],test_data[1],test_data[2],idx[:128],configs['device'],seq_length=configs['seq_length'],mode='voc')   
    loss_, recon_obs_, pred_obs_,action_loss_,recon_loss_,latent_kl_,_ = model(obs_test, act_test, rew_test,start_pos=idx[:128])
    return (loss_, recon_obs_, pred_obs_,action_loss_,recon_loss_,latent_kl_), (obs_test,rew_test,act_test)

# In[] spk

class cache_anything():
    def __init__(self, path=[],name=None):
        if not os.path.exists(path):
            os.makedirs(path)
        self.path = path
        self.count=0
        self.name = name or 'cache_data'
    
    def cache(self,cache):
        with open(self.path+self.name+'_'+str(self.count)+'.pkl','wb') as f:
            pickle.dump(cache,f)
        self.count+=1

def go_through_dataset(model,game_info,game_info_gpu,reward_gpu,action_gpu,FR_gpu,device,seq_length,batch_size,returnFR=False):
    y_train=[]
    losses_train=[]
    y_test=[]
    losses_test=[]
    FR_train=[]
    FR_test=[]
    train_idx, test_idx = split_train_test_dataset(game_info.shape[0],mode='middle',seq_length=seq_length)
    for i_train, (FR_, observation, rew, act, idx) in enumerate(
            generate_test_batch(game_info_gpu, reward_gpu, action_gpu, 
                                FR_gpu, train_idx, device, seq_length,batch_size=batch_size, tensor=True)):
        y, losses = model(observation, act, rew, FR_, start_pos=idx)
        y_train.append(deformat(y))
        losses_train.append(deformat(losses))
        FR_train.append(deformat(FR_))
    for i_test, (FR_, observation, rew, act, idx) in enumerate(
            generate_test_batch(game_info_gpu, reward_gpu, action_gpu, 
                                FR_gpu, test_idx, device, seq_length,batch_size=batch_size, tensor=True)):
        y, losses = model(observation, act, rew, FR_, start_pos=idx)
        y_test.append(deformat(y))
        losses_test.append(deformat(losses))
        FR_test.append(deformat(FR_))
    if returnFR==False:
        return y_train, losses_train, y_test, losses_test
    else:
        return y_train, losses_train, y_test, losses_test,FR_train, FR_test

def split_train_test_dataset(n_sample, mode='last',ratio=.1, seq_length=0,exist_history=False):
    if exist_history==True:
        start = seq_length
    else:
        start = 0
    if mode=='last':
        i_ = round(n_sample*(1-ratio))
        train_idx = np.array(range(start,i_-seq_length))
        test_idx = np.array(range(i_, n_sample-seq_length))
    if mode=='middle':
        i1 = round(n_sample*(1-ratio)/2)
        i2 = round(n_sample*(1+ratio)/2)
        train_idx = np.concatenate((range(start,i1-seq_length),range(i2,n_sample-seq_length)))
        test_idx = np.array(range(i1, i2-seq_length))

    return train_idx, test_idx


def visualizeFR(FR, y, sample=0,nrows=5, ncols=5,title=None):
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols)
    for j, ax in enumerate(axes.flat):
        ax.plot(deformat(FR)[sample,:,j])
        ax.plot(deformat(y)[sample,:,j])
        ax.set_title(f'Neuron {j}')
        ax.axis('off')
    if title is not None:
        fig.text(0.45,0.05,title)
    plt.show()

def normalize_data(data,normalization,device):
    if normalization is None:
        FR_gpu = format_processor(data, device)
    elif normalization == 'zscore' and normalization!='stdnorm_timeregress':
        temp = data
        FR_mean = temp.mean(0)[np.newaxis,:]
        FR_std = temp.std(0)[np.newaxis,:]
        FR_zscored = (temp-FR_mean)/FR_std
        FR_gpu = format_processor(FR_zscored, device)
    elif normalization == 'maxnorm':
        temp = data
        FR_max = temp.max(0)[np.newaxis,:]
        FR_maxnormed = temp/FR_max
        FR_gpu = format_processor(FR_maxnormed, device)
    elif 'stdnorm' in normalization:
        temp = data
        FR_std = temp.std(0)[np.newaxis,:]
        FR_stdnormed = temp/FR_std*10
        if 'timeregress' in normalization:
            FR_stdnormed = regress_time_out(FR_stdnormed,order=3) 
        FR_gpu = format_processor(FR_stdnormed, device)
        
    elif normalization == 'invcdf':
        temp = np.zeros_like(data)
        for i in range(temp.shape[1]):
            sorted_data = np.sort(temp[:,i])
            empirical_cdf = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
            interp_cdf = interp1d( sorted_data, empirical_cdf, kind='linear', bounds_error=False, fill_value=(sorted_data[0], sorted_data[-1]))
            temp[:,i] = interp_cdf(temp[:,i])*10
        FR_gpu = format_processor(temp, device)
    return FR_gpu
    
def regress_time_out(X,order=3):
    t = np.array(list(range(X.shape[0]))).reshape(-1,1)
    t=t-t.mean()
    tx= np.hstack([t**i for i in range(1,order+1)])
    
    reg=[]
    res = np.zeros(X.shape)
    for i in range(X.shape[1]):
        reg.append(LinearRegression().fit(tx,X[:,i]))
        res[:,i] = X[:,i]-reg[i].predict(tx)        
    return res

def interleave_alongaxis1(a,b):
    c = np.empty((a.shape[0],a.shape[1]*2), dtype=a.dtype)
    c[:,0::2] = a
    c[:,1::2] = b            
    return c

class checkpoint_and_stoptraining_spk():
    def __init__(self, configs, path, load_state=False):
        self.cache_loss = 1e100
        self.test_error = []
        self.train_error = []
        self.check_count = 0
        self.path = path
        if not os.path.exists(os.path.split(path)[0]):
            os.makedirs(os.path.split(path)[0])
        self.cache_point=0
        self.records=[]
        self.model_configs = configs
        with shelve.open(self.path) as db:
            db['model_configs'] = configs    
        if load_state==True:
            self.load_state()
    
    def load_state(self):
        with shelve.open(self.path) as db:
            self.state_dict = db['state_dict']
            self.model_configs = db['model_configs']
            (self.train_error,self.test_error,self.cache_point) = db['training_records']
    
    def checkpoint(self,trainerror, testerror, model, records, criter=None):
        self.check_count+=1
        self.test_error.append(testerror)
        self.train_error.append(trainerror)
        self.records.append(records)
        
        if criter is None:
            if self.test_error[-1]<self.cache_loss:
                self.cache_loss = self.test_error[-1]
        
                with shelve.open(self.path) as db:
                    # db["model"] = model
                    db['state_dict'] = model.state_dict()
                    self.state_dict = model.state_dict()
                    
                    training_records = (self.train_error,self.test_error,self.check_count)
                    self.cache_point = self.check_count
                    db['training_records'] = training_records
                    db['extra_records'] = self.records
                    print('checkpoint saved')
            else:
                with shelve.open(self.path) as db:
                    db["training_records"] = (self.train_error,self.test_error,self.cache_point)    
                    db['extra_records'] = self.records
        
        else:
            if criter<self.cache_loss:
                self.cache_loss = criter
                with shelve.open(self.path) as db:
                    # db["model"] = model
                    db['state_dict'] = model.state_dict()
                    self.state_dict = model.state_dict()
                    
                    training_records = (self.train_error,self.test_error,self.check_count)
                    self.cache_point = self.check_count
                    db['training_records'] = training_records
                    db['extra_records'] = self.records
                    print('checkpoint saved')
            else:
                with shelve.open(self.path) as db:
                    db["training_records"] = (self.train_error,self.test_error,self.cache_point)    
                    db['extra_records'] = self.records        

        if self.check_count-self.cache_point>200e10:
            raise StopTrainingException
            
def perturb_FR(FR_batch, ratio=.2, scale=1.):
    n = round(FR_batch.shape[2]*ratio)
    i_neuron = np.random.choice(FR_batch.shape[2],n)
    noise = torch.randn(FR_batch.shape[0],FR_batch.shape[1],n, device=FR_batch.device) * scale
    FR_batch[...,i_neuron] = FR_batch[...,i_neuron].add_(noise)
    return FR_batch

def compute_similarity(data1,data2,slice_axis=0, norm=False):
    data1 = np.moveaxis(deformat(data1),slice_axis,0).reshape(data1.shape[0],-1)
    data2 = np.moveaxis(deformat(data2),slice_axis,0).reshape(data2.shape[0],-1)
    cosdist = np.diag(cosine_distances(data1,data2))
    if norm==True:
        cosdist = (cosdist-cosdist.min())/(cosdist.max()-cosdist.min())
    return cosdist

def get_contrastive_batch(game_info_gpu, reward_gpu, action_gpu, FR, all_idx, i_starts, 
                          device, seq_length, batch_size, norm=False,single_batch=False,
                          returnFR=False, dist_type='cosine_dist'):
    
    dat1 = get_batch_from_torchtensor(game_info_gpu,reward_gpu,action_gpu,i_starts,device,seq_length=seq_length,mode='voc')   
    FR1 = get_FR_batch(FR, i_starts, 'cpu', seq_length=seq_length)
    if single_batch==False:
        ref_idx = np.random.choice(all_idx,size=(batch_size,))
        dat2 = get_batch_from_torchtensor(game_info_gpu,reward_gpu,action_gpu,ref_idx,device,seq_length=seq_length,mode='voc')   
        FR2 = get_FR_batch(FR, ref_idx, 'cpu', seq_length=seq_length)
        
        dissimilarity = torch.Tensor(compute_similarity(FR1, FR2, norm=norm).copy()).float().to(device)
        if returnFR==False:
            return dat1, dat2, dissimilarity, i_starts, ref_idx
        elif returnFR==True:
            return dat1, dat2, dissimilarity, i_starts, ref_idx, FR1.to(device),FR2.to(device)
        
    elif single_batch==True:
        fr = einops.rearrange(FR1,'b t n->b (t n)')
        if dist_type=='cosine_dist':
            cos_dists = torch.Tensor(cosine_distances(deformat(fr)))
            mask = torch.triu(torch.ones_like(cos_dists),diagonal=1).bool()
            dissimilarity = cos_dists[mask].float().to(device)
        elif dist_type=='euclidean':
            dist = torch.sqrt(((fr.T[:,None,:] - fr.T[:,:,None]) ** 2).sum(dim=0))
            mask = torch.triu(torch.ones_like(dist),diagonal=1).bool()
            dissimilarity = dist[mask].float().to(device)
            
        if returnFR==False:
            return dat1, dissimilarity, i_starts
        elif returnFR==True:
            return dat1, dissimilarity, i_starts, FR1.to(device)

def visualize_similarity(tar,pred,title=None):
    plt.figure(figsize=[10,2])
    plt.plot(deformat(tar))
    plt.plot(deformat(pred))
    plt.title(title)
    plt.show()
    
def balanced_sampling(allidx, i, batch_size, search_range=32):
    b0 = np.array(allidx[i:i+batch_size])
    b1 = b0 + np.random.choice(search_range*2,size=b0.shape)-search_range
    while np.any([x not in allidx for x in b1]):
        b1 = b0 + np.random.choice(search_range*2,size=b0.shape)-search_range
    return [*b0,*b1]

def sort_pred_and_tar(pred, tar):
    out2, idx = torch.sort(tar)
    out1 = pred[idx]
    return out1, out2

def generalized_simloss(tar, pred,mode='vanilla',temperature=1):
    if mode=='vanilla':
        P = F.softmax(-tar/temperature, dim=0)
        Q = F.softmax(-pred/temperature, dim=0)
        loss = torch.sum(P*torch.log(P/Q))
    elif mode=='balanced_kld':
        P = F.softmax(-tar/temperature, dim=0)
        Q = F.softmax(-pred/temperature, dim=0)
        loss = 1/2*(torch.sum(P*torch.log(P/Q)) + torch.sum(Q*torch.log(Q/P)))
    elif mode=='balanced_p':
        # if the mode is balanced_p, the input of target & predicted distance should be matrices instead of triu elements
        diag_mask = torch.eye(tar.shape[0]).bool().to(tar.device)
        pred[diag_mask] = 1e9
        tar[diag_mask] = 1e9
        Q = torch.exp(-pred/temperature)/torch.exp(-pred/temperature).sum()*2
        P = (torch.exp(-tar/temperature)/torch.exp(-tar/temperature).sum(0)+torch.exp(-tar/temperature)/torch.exp(-tar/temperature).sum(1))/2/tar.shape[0]*2 
        mask = torch.triu(torch.ones_like(Q),diagonal=1).bool()
        loss = torch.sum(P[mask]*torch.log(P[mask]/Q[mask]))
    elif mode=='balanced_p_t':
        # if the mode is balanced_p, the input of target & predicted distance should be matrices instead of triu elements
        diag_mask = torch.eye(tar.shape[0]).bool().to(tar.device)
        pred[diag_mask] = 1e9
        tar[diag_mask] = 1e9
        Q = 1/(1+pred)/(1/(1+pred)).sum()*2
        P = (torch.exp(-tar/temperature)/torch.exp(-tar/temperature).sum(0)+torch.exp(-tar/temperature)/torch.exp(-tar/temperature).sum(1))/2/tar.shape[0]*2 
        mask = torch.triu(torch.ones_like(Q),diagonal=1).bool()
        loss = torch.sum(P[mask]*torch.log(P[mask]/Q[mask]))
        
    return loss


def plot_gaussian_contour(mean, cov, n_sigma=2, n_points=100,color=[0,0,0]):
    # Get eigenvalues and eigenvectors
    eigenvals, eigenvecs = np.linalg.eigh(cov)
    
    # Calculate angles for parametric equation of ellipse
    theta = np.linspace(0, 2*np.pi, n_points)
    
    # Calculate chi-square value for desired sigma level
    chi2_val = chi2.ppf(0.68, df=2)  # 1 sigma = 68% confidence
    scaling = np.sqrt(chi2_val * eigenvals)
    
    # Scale for different sigma levels
    scaling *= n_sigma
    
    # Generate ellipse points
    ellipse_x = (scaling[0] * np.cos(theta) * eigenvecs[0, 0] + 
                 scaling[1] * np.sin(theta) * eigenvecs[0, 1])
    ellipse_y = (scaling[0] * np.cos(theta) * eigenvecs[1, 0] + 
                 scaling[1] * np.sin(theta) * eigenvecs[1, 1])
    
    # Shift by mean
    ellipse_x += mean[0]
    ellipse_y += mean[1]
    
    # Plot
    # plt.figure(figsize=(8, 6))
    plt.plot(ellipse_x, ellipse_y,color=color,linewidth=2)
    # plt.plot(mean[0], mean[1])
    # 
    plt.axis('equal')
    # plt.grid(True)
    # plt.legend()
    return plt.gca()

label_encoder = LabelEncoder()
def prepare_data(i_dataset,DataPath,boarddata_path,device='cuda'):
    game_info,action,inds = loaddata(i_dataset,DataPath,boarddata_path)
    observation = format_processor(label2voc(game_info),device)
    s_ = einops.rearrange(observation[:,:,2:34,:,:],'n t h w c->n h w (t c)')        
    action_n = label_encoder.fit_transform(action)
    s_gpu,action_gpu = format_processor(s_, device),format_processor(action_n, device, dtype=torch.long)
    return game_info, action, inds, observation, s_, action_n,s_gpu,action_gpu
    

def _default_prepare_data_workers(n_sessions):
    if n_sessions <= 0:
        return 1

    slurm_cpus = os.environ.get('SLURM_CPUS_PER_TASK')
    if slurm_cpus is not None:
        try:
            n_workers = int(slurm_cpus)
        except ValueError:
            n_workers = os.cpu_count() or 1
    else:
        n_workers = os.cpu_count() or 1

    return max(1, min(n_sessions, n_workers))


def prepare_concat_data_parallel(sess,DataPath,boarddata_path,del_index=None,device='cuda',n_workers=None):
    from concurrent.futures import ThreadPoolExecutor

    sess = list(sess)
    if n_workers is None:
        n_workers = _default_prepare_data_workers(len(sess))
    else:
        n_workers = max(1, min(len(sess), int(n_workers)))

    print(f'prepare_concat_data_parallel: n_workers={n_workers}, n_sessions={len(sess)}')

    def _load_one(i_dataset):
        print(f'loading: {i_dataset}-th session')
        return prepare_data(i_dataset,DataPath,boarddata_path,device=device)

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        outputs = list(executor.map(_load_one, sess))

    return _concat_prepare_data_outputs(outputs)

def gather_test_statistics(model, s_gpu_test, action_gpu_test, batch_size=512):
      was_training = model.training
      model.eval()

      total_loss = 0.0
      total_correct = 0
      total_samples = 0

      with torch.no_grad():
          n_samples = s_gpu_test.shape[0]
          for start in range(0, n_samples, batch_size):
              end = min(start + batch_size, n_samples)
              dat1 = (
                  s_gpu_test[start:end, ...],
                  action_gpu_test[start:end].long()
              )

              y, loss = model(dat1)
              batch_n = end - start

              total_loss += loss.item() * batch_n
              total_correct += (y.argmax(1) == dat1[1]).sum().item()
              total_samples += batch_n

      if was_training:
          model.train()

      return total_loss / total_samples, total_correct / total_samples


DATA_SPLIT_SETS = ('train', 'validate', 'test')


def read_data_split_csv(split_csv_path, subject='detron'):
    import csv

    rows = []
    with open(split_csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        expected_fields = ['subject', 'set', 'session_index', 'filename']
        if reader.fieldnames != expected_fields:
            raise ValueError(
                f'Unexpected CSV fields: {reader.fieldnames}. Expected: {expected_fields}'
            )

        for row in reader:
            if row['subject'] != subject:
                continue
            if row['set'] not in DATA_SPLIT_SETS:
                raise ValueError(f"Unexpected set value in CSV: {row['set']}")
            rows.append({
                'subject': row['subject'],
                'set': row['set'],
                'session_index': int(row['session_index']),
                'filename': row['filename'],
            })

    if not rows:
        raise ValueError(f'No rows found for subject: {subject}')

    return rows


def load_split_for_files(file_list, split_csv_path, subject='detron', strict=True):
    available_files = set(file_list)
    rows = read_data_split_csv(split_csv_path, subject=subject)

    missing = [row['filename'] for row in rows if row['filename'] not in available_files]
    if missing and strict:
        missing_preview = ', '.join(missing[:10])
        if len(missing) > 10:
            missing_preview += f', ... ({len(missing)} total)'
        raise FileNotFoundError(
            f'{len(missing)} files from split CSV are missing from file_list: {missing_preview}'
        )

    split = {set_name: [] for set_name in DATA_SPLIT_SETS}
    for row in rows:
        if (not strict) and row['filename'] not in available_files:
            continue
        split[row['set']].append(row['filename'])

    assigned_files = {row['filename'] for row in rows}
    extra_files = [filename for filename in file_list if filename not in assigned_files]

    return split['train'], split['validate'], split['test']


data_split_readcsv = read_data_split_csv


def filenames_to_session_indices(file_list, filenames):
    duplicate_files = sorted({filename for filename in file_list if file_list.count(filename) > 1})
    if duplicate_files:
        duplicate_preview = ', '.join(duplicate_files[:10])
        if len(duplicate_files) > 10:
            duplicate_preview += f', ... ({len(duplicate_files)} total)'
        raise ValueError(f'Duplicate filenames in file_list: {duplicate_preview}')

    file_to_index = {filename: i for i, filename in enumerate(file_list)}
    missing = [filename for filename in filenames if filename not in file_to_index]
    if missing:
        missing_preview = ', '.join(missing[:10])
        if len(missing) > 10:
            missing_preview += f', ... ({len(missing)} total)'
        raise FileNotFoundError(f'{len(missing)} split files are missing locally: {missing_preview}')

    return np.array([file_to_index[filename] for filename in filenames])


def load_split_indices_for_file(file_list, split_csv_path, subject='detron', strict=True):
    train_files, validate_files, test_files = load_split_for_files(
        file_list, split_csv_path, subject=subject, strict=strict
    )
    return (
        filenames_to_session_indices(file_list, train_files),
        filenames_to_session_indices(file_list, validate_files),
        filenames_to_session_indices(file_list, test_files),
    )


# ---- migrated attention/eye-analysis code ----
# -*- coding: utf-8 -*-
"""
Created on Thu Apr 18 20:50:27 2024

@author: lzq19
"""
# several parallel methods of computing the correlation between relevancy and fixation dwell time


import os
CodePath = os.path.dirname(os.path.abspath(__file__))
RootPath = os.path.dirname(CodePath)
DataPath = os.path.join(RootPath,'data')
os.chdir(CodePath)
from scipy.special import softmax
import sys
from sklearn.preprocessing import LabelEncoder
label_encoder = LabelEncoder()
import pickle
from scipy import stats,ndimage
import pandas as pd
from tqdm import tqdm
from scipy.spatial.distance import cdist
from math import ceil,floor
from functools import reduce
from scipy import signal
from matplotlib.gridspec import GridSpec
from scipy.stats import entropy
import networkx as nx
from sklearn.linear_model import LinearRegression
from scipy.optimize import minimize
from sklearn.decomposition import PCA,NMF,SparseCoder,fastica,DictionaryLearning,MiniBatchDictionaryLearning,FastICA
import random
import warnings
from matplotlib.patches import Rectangle
# In[]
def prepare_data(i_dataset,DataPath,boarddata_path):
    game_info,action,inds = loaddata(i_dataset,DataPath,boarddata_path)
    observation = format_processor(label2voc(game_info),device)
    s_ = einops.rearrange(observation[:,:,2:34,:,:],'n t h w c->n h w (t c)')        
    action_n = label_encoder.fit_transform(action)
    s_gpu,action_gpu = format_processor(s_, device),format_processor(action_n, device)
    return game_info, action, inds, observation, s_, action_n,s_gpu,action_gpu
    
def scatter_hist(x, y, bins=30, xlabel='X data', ylabel='Y data', scatter_kwargs={}, hist_kwargs={}):
    """
    Plots a scatter plot with a histogram on each axis.

    Parameters:
    - x, y: Input data arrays.
    - bins: Integer or sequence, histogram bin size or sequence of bin edges.
    - xlabel, ylabel: Labels for the axes.
    - scatter_kwargs: Keyword arguments for plt.scatter.
    - hist_kwargs: Keyword arguments for plt.hist.
    """
    # Create figure and gridspec
    fig = plt.figure(figsize=(8, 8))
    gs = GridSpec(3, 3, figure=fig)
    
    # Define the axes
    ax_scatter = fig.add_subplot(gs[1:3, 0:2])
    ax_histx = fig.add_subplot(gs[0, 0:2], sharex=ax_scatter)
    ax_histy = fig.add_subplot(gs[1:3, 2], sharey=ax_scatter)
    
    # Plot scatter
    ax_scatter.scatter(x, y, **scatter_kwargs)
    ax_scatter.set_xlabel(xlabel)
    ax_scatter.set_ylabel(ylabel)
    
    # Plot histograms
    ax_histx.hist(x, bins=bins, alpha=0.7, **hist_kwargs)
    ax_histy.hist(y, bins=bins, orientation='horizontal', alpha=0.7, **hist_kwargs)
    
    # Hide histogram axes
    ax_histx.axis('off')
    ax_histy.axis('off')
    
    # Adjust subplot params
    plt.tight_layout()
    
def generate_relevance(model, input, index=None):
    output, loss = model(input,register_hook=True)
    
    if index is None:
        index = torch.argmax(output,dim=1).item()

    one_hot = torch.zeros((1, output.size(-1)), device=output.device)
    one_hot[:, index] = 1

    one_hot = (one_hot * output).sum()
    model.zero_grad()
    one_hot.backward(retain_graph=False)
    
    num_tokens = model.encode[0].attn.get_attention_map().shape[-1]
    R = torch.stack([torch.eye(num_tokens, num_tokens) for _ in range(output.shape[0])],dim=0)
    for blk in model.encode:
        grad = blk.attn.get_attn_gradients()
        cam = blk.attn.get_attention_map()
        cam = avg_heads(cam, grad).detach().cpu()
        R += apply_self_attention_rules(R, cam)
    # return R[0, 1:]
    return R[:,0,1:].squeeze() # the procedure involve grad calculation, so the batch size has to be one


def generate_attnrollout(model,input):
    output, loss = model(input,register_hook=True)
    A = []
    for blk in model.encode:
        cam = blk.attn.get_attention_map()
        A.append(deformat(cam))
    A_ = [np.mean(x,axis=1)*0.5+np.repeat(np.eye(x.shape[-1])[np.newaxis,:,:]*0.5,x.shape[0],axis=0) for x in A]
    A_.reverse()

    A_rollout = [reduce(np.dot, [x[i,:,:] for x in A_]) for i in range(A_[0].shape[0])]
    return A_rollout[0][0,1:]

def generate_attnrollout_by_layer_and_head(model,input):
    output, loss = model(input,register_hook=True)
    A = []
    for blk in model.encode:
        cam = blk.attn.get_attention_map()
        A.append(deformat(cam))
    A_ = [np.mean(x,axis=1)*0.5+np.repeat(np.eye(x.shape[-1])[np.newaxis,:,:]*0.5,x.shape[0],axis=0) for x in A]
    A_.reverse()

    A_rollout = [reduce(np.dot, [x[i,:,:] for x in A_]) for i in range(A_[0].shape[0])]
    return A_rollout[0][0,1:], A_.reverse(), A

def attn_reshape(attn,configs):
    a = einops.rearrange(attn, '(h w)->h w',w=configs['W']//configs[
        'ker_size'][1])
    a = np.repeat(np.repeat(a,configs['ker_size'][0],axis=0),configs['ker_size'][1], axis=1)
    if configs['H']<36:
        p = (36-configs['H'])//2
        a = np.vstack((np.zeros((p,configs['W'])),a,np.zeros((p,configs['W']))))
    return a

def avg_heads(cam, grad):
    cam = cam.reshape(cam.shape[0],-1, cam.shape[-2], cam.shape[-1])
    grad = grad.reshape(grad.shape[0],-1, grad.shape[-2], grad.shape[-1])
    cam = grad * cam
    cam = cam.clamp(min=0).mean(dim=1)
    return cam

def apply_self_attention_rules(R_ss, cam_ss):
    R_ss_addition = torch.matmul(cam_ss, R_ss)
    return R_ss_addition

def pairwise_distance(A,B):
    dif = A[:, np.newaxis, :] - B[np.newaxis, :, :]
    dist = np.sqrt(np.sum(dif**2,axis=2))
    return dist

def load_humandata(datapath,device='cuda'):
    with open(datapath, 'rb') as f:
        board_info, actions, inds = pickle.load(f)
    
    s_ = einops.rearrange(torch.Tensor(board_info[:,:,2:34,:,:]),'b f h w d->b h w (f d)').to(device)
    action_n = torch.Tensor(label_encoder.fit_transform(actions)).long().to(device)
    return s_, action_n, inds

def prepare_data(i_dataset,DataPath,boarddata_path,device='cuda'):
    game_info,action,inds = loaddata(i_dataset,DataPath,boarddata_path)
    observation = format_processor(label2voc(game_info),device)
    s_ = einops.rearrange(observation[:,:,2:34,:,:],'n t h w c->n h w (t c)')        
    action_n = label_encoder.fit_transform(action)
    s_gpu,action_gpu = format_processor(s_, device),format_processor(action_n, device).long()
    return game_info, action, inds, observation, s_, action_n,s_gpu,action_gpu

def center_of_walkable_tiles_in_attended_patch(R,attn_idx,wall,configs):
    mask = np.zeros_like(R)
    mask[attn_idx]=1
    mask = attn_reshape(mask, configs)
    wall[:3,:]=1
    wall[34:,:]=1
    wall[13:16,:5]=1
    wall[19:22,:5]=1
    wall[13:16,23:28]=1
    wall[19:22,23:28]=1
    
    return np.flipud(np.stack(np.where((mask==1)&(wall==0)))).T # listed in the matrix index, therefore the order before flip is [[y1,y2,...],[x1,x2,...]]

def min_eye_tile_dist(eye, tile):
    p_dist = pairwise_distance(eye, tile)
    return p_dist.min(1)

def hist_diff(d1,d2,xlim=5):
    dif = np.array([np.nanmean(x)-np.nanmean(y) for x,y in zip(d1,d2)])
    dif = dif[dif==dif]
    t_statistic, p_value = stats.ttest_1samp(dif, 0)
    plt.hist(dif,100)
    plt.axvline(0, color='black', linestyle='-', linewidth=0.8, label='Mean')
    plt.axvline(np.nanmean(dif), color='red', linestyle='dashed', linewidth=1, label='Mean')
    plt.title(f'p-value={p_value:.4}')
    plt.xlim([-xlim,xlim])
    plt.show()

def coor2tokind(coor):
    numcode=np.arange(1,225).reshape(16,-1)
    x,y = np.array(coor)//2
    if len(np.array(coor).shape)==1:
        return numcode[int(y), int(x)]
    else:
        return [numcode[int(y0),int(x0)] for y0,x0 in zip(y,x)]

def tokind2coor(tokin): 
    # the tokind start from 1 (0 is the cls token), the input should account for this offset
    numcode=np.arange(1,225).reshape(16,-1)
    y,x = np.where(numcode==tokin)
    y,x = y.item(), x.item()
    return [(x*2,y*2+2),(x*2+1,y*2+2),(x*2,y*2+1+2),(x*2+1,y*2+1+2)] # the data fed into the model is (28,32)

def sample_eyes(eyex,eyey,vector_ind,n_tiles_eye,mode,offset=0,tol=1/5,keeplen=False):
    if mode=='human':
        eyes_ = np.array(list(zip(eyex,eyey))[vector_ind-n_tiles_eye+offset:vector_ind+offset])
    else:
        eyes_ = np.array(list(zip(eyex,eyey))[vector_ind-25*n_tiles_eye+offset:vector_ind+offset])
    del_i = (eyes_[:,0]<-1)|(eyes_[:,0]>28)|(eyes_[:,1]<-1)|(eyes_[:,1]>36)
    if np.sum(del_i)/len(eyes_)>tol:
        return None
    if keeplen is True:
        eyes_[del_i,:] = np.nan
    else:
        eyes_ = np.delete(eyes_,del_i,axis=0)
    return eyes_

def sample_joysticktime(js,act,board_inds):
    js_time = []
    skip_junc = []
    
    for i,_ in enumerate(board_inds):
        # vector_ind = np.where(spk_df.index==board_inds[i][1])[0][0]
        vector_ind = np.where(np.arange(len(js))==board_inds[i][1])[0][0]
        upbound = vector_ind+37
        # upbound = np.where(act[vector_ind+37:]!=0)[0][0] + vector_ind+37
        
        # if vector_ind>junc_ind[0]:
        #     i_pre = junc_ind[junc_ind<vector_ind][-1]
        # else:
        #     i_pre=0
        i_pre = 0
        
        # js_window = js[i_pre:upbound]==act[vector_ind+37:][act[vector_ind+37:]!=0][0]
        js_window = js[i_pre:upbound]==act[i]
        # js_window = js[:vector_ind+25]==js[:vector_ind+25][js[:vector_ind+25]!=0][-1]
        js_dif = js_window[1:]*1-js_window[:-1]*1
        if len(np.where(js_dif==1)[0])>0:
            js_ind = np.where(js_dif==1)[0][-1] + i_pre
            js_time.append(vector_ind+25-js_ind)
        else:
            skip_junc.append(i)
            
    return js_time,skip_junc

def reorder(df_data):
    dt = [x.split('-') for x in df_data['DayTrial']]
    t_num = np.array([eval(x[0])*100+eval(x[1]) for x in dt])*1e5+df_data['Step'].values
    df_data['order_code'] = t_num
    df_data = df_data.sort_values('order_code')
    return df_data

# def plot_component_contributions(norm_ratio,sortdim=0):
#     clr = [[0.92156863, 0.74901961, 0.4],[0.38823529, 0.54509804, 0.55294118],[0.76470588, 0.47843137, 0.41176471]]

#     sort_i = norm_ratio[sortdim,:].argsort()
#     plt.figure(figsize=(10,3))
#     plt.fill_between(np.arange(norm_ratio.shape[1]),0, norm_ratio[0,sort_i], 
#                      color=clr[0], alpha=1)
#     plt.fill_between(np.arange(norm_ratio.shape[1]), norm_ratio[0,sort_i], 
#                      norm_ratio[:2,sort_i].sum(0), color=clr[1], alpha=1)
#     plt.fill_between(np.arange(norm_ratio.shape[1]), norm_ratio[:2,sort_i].sum(0), 
#                      norm_ratio[:,sort_i].sum(0), color=clr[2], alpha=1)
    
def attetion_on_pe(configs,model):
    input_pos_emb = posemb_sincos_2d(h=configs['H']/configs['ker_size'][0], 
                                          w=configs['W']/configs['ker_size'][1], 
                                          dim=configs['patch_emb_dim']).to(model.device)
    input_pos_emb = input_pos_emb.view(1,input_pos_emb.shape[0],configs['patch_emb_dim'])
    inp = torch.cat((model.act_token, input_pos_emb), dim=1)
    x,attn,q,k,v = model.encode[0].attn(inp)
    # pe_a=[]
    # for i in range(attn.shape[1]):
    #     pe_a.append(attn_reshape(deformat(attn[0,i,0,1:]),configs)[2:34])
    return  attn[0]

# def attention_on_pe_plus_wall(configs,model,wall):
    

# jaccard index
def jaccard_similarity(set1, set2):
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    return intersection / union

# Dice's Coefficient 
def dices_coefficient(set1,set2):
    return len(set1.intersection(set2))*2/(len(set1)+len(set2))


def load_df_data(path):
    dftest = pd.read_pickle(path)
    df0 = pd.concat([each[1] for each in dftest])
    dt = [x.split('-') for x in df0['DayTrial']]
    t_num = np.array([eval(x[0])*100+eval(x[1]) for x in dt])*1e5+df0['Step'].values
    df0['order_code'] = t_num
    df0 = df0.sort_values('order_code')
    return df0

def plot_eye_diff(attn_eye, ref_eye):
    dif = np.array(attn_eye)-np.array(ref_eye)
    t_statistic, p_value = stats.ttest_1samp(dif, 0)
    plt.hist(dif,100)
    plt.axvline(0, color='black', linestyle='-', linewidth=0.8, label='Mean')
    plt.axvline(np.mean(dif), color='red', linestyle='dashed', linewidth=1, label='Mean')
    plt.title(f'p-value={p_value:.4}')
    plt.show()
    
def assign_junction_labels(s_):
    
    wall = deformat(s_[0,:,:,0])
    adj_diff = (wall[2:,1:-1]==wall[1:-1,1:-1])*1 + (wall[:-2,1:-1]==wall[1:-1,1:-1])*1 + (
        wall[1:-1,2:]==wall[1:-1,1:-1])*1 + (wall[1:-1,:-2]==wall[1:-1,1:-1])*1
    adj_diff = np.pad(adj_diff,((1,1),(1,1)),mode='constant',constant_values=1)
    
    diag_diff = (wall[2:,2:]==wall[1:-1,1:-1])*1 + (wall[:-2,2:]==wall[1:-1,1:-1])*1 + (
        wall[2:,:-2]==wall[1:-1,1:-1])*1 + (wall[:-2,:-2]==wall[1:-1,1:-1])*1
    diag_diff = np.pad(diag_diff,((1,1),(1,1)),mode='constant',constant_values=1)
    
    junctions = np.where((adj_diff>=3)*(diag_diff==0))
    junction_labels=[]
    for i, smp in enumerate(deformat(s_)):
        # break
        pacman_pos = np.where(smp[...,-1])
        manhdist2junc = np.abs(pacman_pos[0]-junctions[0])+np.abs(pacman_pos[1]-junctions[1])
        i_junc = np.argmin(manhdist2junc)
        junction_labels.append(i_junc)
    
    junction_labels = np.array(junction_labels)
    return junction_labels, junctions

def generate_wall(s_):
    wall = np.pad(deformat(s_[0,:,:,0]),((2,2),(0,0)))
    wall[:3,:]=1
    wall[34:,:]=1
    wall[13:16,:5]=1
    wall[19:22,:5]=1
    wall[13:16,23:28]=1
    wall[19:22,23:28]=1
    return wall

def generate_walkable_map(s_):
    w = 1-generate_wall(s_)
    w[16:19,11:17]=0
    return w

def augmentedly_average_layer2_attnweight(s_,a_,model,configs,feat_count=None,
                                          running_mean=None,n_heads=2,softmax=True):
    if softmax==True:
        arl,al = attention_all(s_,a_,model)
    elif softmax==False:
        # al=[]
        
        # for i in tqdm(range(s_.shape[0])):
        #     dat1 = s_[i:i+1,...], a_[i:i+1].long()
        #     output, loss = model(dat1,register_hook=True)
        #     A = []
        #     for blk in model.encode:
        #         cam = blk.attn.get_unnormed_attn_map()
        #         A.append(deformat(cam))
                
        #     al.append([*[A[0][0,i,0,1:] for i in range(A[0].shape[1])],
        #                   *[A[1][0,i,0,1:] for i in range(A[1].shape[1])]])
        
        al=[]
        for i in tqdm(range(0,ceil(s_.shape[0]/128)*128,128)):
            dat1 = s_[i:i+128,...], a_[i:i+128].long()
            output, loss = model(dat1,register_hook=True)
            A = []
            for blk in model.encode:
                cam = blk.attn.get_unnormed_attn_map()
                A.append(deformat(cam))
                
            # al1.append([[[A[0][j,k,0,1:] for j in range(A[0].shape[0])] for k in range(A[0].shape[1])],
                          # [[A[1][j,k,0,1:]for j in range(A[0].shape[0])] for k in range(A[1].shape[1])]])
            al.append([[A[0][:,k,0,1:] for k in range(A[0].shape[1])],
                          [A[1][:,k,0,1:] for k in range(A[1].shape[1])]])
            
        al = einops.rearrange( np.concatenate(al,axis=2), 'l h n d -> n (l h) d')
        
    junction_labels,junctions = assign_junction_labels(s_)
    
    if running_mean is None:
        running_mean = [[np.zeros(s_[0].shape) for _ in range(len(junctions[0]))] for _ in range(n_heads)]
        feat_count = [[np.zeros(s_[0].shape) for _ in range(len(junctions[0]))] for _ in range(n_heads)]
        
    for head in range(n_heads):
        weight = np.array(al)[:,head+n_heads,:] # only include the second layer attentions
        # attn_weights = weight/weight.sum(1,keepdims=True) 
        attn_weights = weight
        
        attn_weights_reshape = np.array([attn_reshape(w,configs) for w in attn_weights])[:,2:34,:]
        feat_x_attn = deformat(s_)*attn_weights_reshape[...,np.newaxis]

        for i, junc in enumerate(np.unique(junction_labels)):
            new_count = deformat(s_)[junction_labels==junc].sum(0)
            new_count[new_count==0]=1e-5
            fxa_mean = (feat_x_attn[junction_labels==junc].sum(0) + 
                        running_mean[head][junc]*feat_count[head][junc])/(
                            new_count+feat_count[head][junc])
            fxa_mean[...,0] = deformat(s_)[0,...,0]
            fxa_mean[...,17] = deformat(s_)[0,...,17]
            
            running_mean[head][junc] = fxa_mean.copy()
            new_count[new_count<1]=0
            feat_count[head][junc] += new_count
    
    return running_mean, feat_count

def weighted_lr_align(w_mean,f_count):
    w_mean = np.array(w_mean)
    f_count = np.array(f_count)
    
    coefs=[]
    for head in range(w_mean.shape[0]):
        coefs.append([])
        for junc in range(w_mean.shape[1]):
            template = (w_mean[head,junc,:,:,18]+w_mean[head,junc,:,:,1])/2
            coefs[-1].append([])
            for feat in np.concatenate((np.arange(1,17),np.arange(18,34))):
                weights = f_count[head,junc,:,:,feat]
                model = LinearRegression()
                # model.fit(template.ravel().reshape(-1,1),w_mean[head,junc,:,:,feat].ravel(), sample_weight=weights.ravel())
                
                model.fit(template.ravel().reshape(-1,1),w_mean[head,junc,:,:,feat].ravel())
                coefs[-1][-1].append(np.array((model.intercept_, model.coef_.item())))
    coefs = np.array(coefs)
    return coefs

def downsample(group,interval=6):
    n_samples = len(group)
    n_downsampled = n_samples //interval
    remainder = n_samples % interval
    if n_downsampled == 0 and remainder > 0:
        return group.iloc[-1:]
    downsampled = group.iloc[interval-1 : interval * n_downsampled][::interval]
    if remainder > 0:
        last_sample = group.iloc[-1:]
        downsampled = pd.concat([downsampled, last_sample])
    return downsampled

def get_allattn(model,s_,a_,softmax=True):
    al=[]
    for i in tqdm(range(0,ceil(s_.shape[0]/128)*128,128)):
        dat1 = s_[i:i+128,...], a_[i:i+128].long()
        output, loss = model(dat1,register_hook=True)
        A = []
        for blk in model.encode:
            if softmax==True:
                cam = blk.attn.get_attention_map()
            elif softmax==False:
                cam = blk.attn.get_unnormed_attn_map()
            A.append(deformat(cam))
            
        al.append([[A[0][:,k,0,1:] for k in range(A[0].shape[1])],
                      [A[1][:,k,0,1:] for k in range(A[1].shape[1])]])
        
    al = einops.rearrange( np.concatenate(al,axis=2), 'l h n d -> n (l h) d')
    return al

def get_rollout_attn(model,inp,softmax=True):
    s_,a_=inp
    al=[]
    ar=[]
    for i in tqdm(range(0,ceil(s_.shape[0]/128)*128,128)):
        dat1 = s_[i:i+128,...], a_[i:i+128].long()
        output, loss = model(dat1,register_hook=True)
        A = []
        atil=[]
        for blk in model.encode:
            cam_n = blk.attn.get_attention_map()
            cam_un = blk.attn.get_unnormed_attn_map()
            atil.append(deformat(cam_n))
            if softmax==True:
                A.append(deformat(cam_n))
            elif softmax==False:
                A.append(deformat(cam_un))
            
        # import ipdb;ipdb.set_trace()
        A_ = [np.mean(x,axis=1)*0.5+np.repeat(np.eye(x.shape[-1])[np.newaxis,:,:]*0.5,x.shape[0],axis=0) for x in atil]
        A_.reverse()
        al.append(np.array([[A[0][:,k,0,1:] for k in range(A[0].shape[1])],
                      [A[1][:,k,0,1:] for k in range(A[1].shape[1])]]))
        ar.append(np.array([reduce(np.dot, [x[i,:,:] for x in A_]) for i in range(A_[0].shape[0])])[:,0,1:])

    return np.concatenate(ar),np.concatenate(al,axis=2)


def outofmaze(x,y):
    return (x<0) or (x>27) or (y<0) or (y>31)

def get_attns(model,s1,a_,softmax=True):
    # render_2frame_seq(deformat(s1[0]))
    dat1 = s1, a_[:1].long()
    _, _ = model(dat1,register_hook=True)
    A = []
    for blk in model.encode:
        if softmax==True:
            cam = blk.attn.get_attention_map()
        elif softmax==False:
            cam = blk.attn.get_unnormed_attn_map()
        A.append(deformat(cam))
    return A

# In[] successor representations
                        


                        


    










# pytorch models
    
# srm1 = SR_models(access_counts ,w_map,count,lr=1e-2,model=1,device='cuda')   
# srm1 = SR_models(access_counts_bydir ,w_map,count,lr=1e-2,model=4,device='cuda')   
# srm1.fit(epochs=100000,print_every=200) 
# recon_wmap = deformat(srm1.predict())

# junc = 6
# feat=14

# sns.heatmap(w_mean[0,junc,:,:,feat])
# plt.show()

# sns.heatmap(recon_wmap[junc,:,:,feat])
# plt.show()


# srm1 = SR_models_flat(ac, w_map,count,lr=1e-2,model=1,device='cuda')   
# srm1 = SR_models_flat(ac_dir, w_map,count,lr=1e-2,model=4,device='cuda')   
# srm1.fit(epochs=100000,print_every=200) 


                
# dist_inv = 1/dist
# dist_inv[dist_inv>1]=0
# distm1 = dist_models_flat(dist_inv, w_map, count)
# distm1.fit(epochs=20000,print_every=1000)


                
# m1 = AttnL2_models_byjunction(ac[0],w_map[0],count[0],device='cuda',model=1)
# m1 = AttnL2_models_byjunction(ac_dir[0],w_map[0],count[0],device='cuda',model=2)
# m1 = AttnL2_models_byjunction(mdist[0],w_map[0],count[0],device='cuda',model=3)
# m1 = AttnL2_models_byjunction(pcs,w_map[0],count[0],device='cuda',model=4)
# m1.fit(epochs=20000,print_every=5000)



                
# In[] 
    
def find_dir(s, walkable):
    # j = junc_labels[i]
    j, junctions = assign_junction_labels(s[np.newaxis,...])
    j=j.squeeze()
    juncs = np.flipud(np.array(junctions)).T
    
    pac_tile = walkable.copy()
    pac_tile[13:17,13:15] = 0
    
    poten_dirs=[]
    for d in range(4):
        if d == 0:
            move = np.array([0,-1])
        elif d == 1:
            move = np.array([-1,0])
        elif d == 2:
            move = np.array([1,0])
        elif d == 3:
            move = np.array([0,1])
        pac = juncs[j] + move
        if pac_tile[pac[1],pac[0]]==1:
            poten_dirs.append(d)
    
    # actual direction
    dx,dy = np.where(s[...,-1]==1)[1] - juncs[j,0],np.where(s[...,-1]==1)[0] - juncs[j,1]
    if dy==-1:
        d = 0
    elif dx==-1:
        d = 1
    elif dx==1:
        d = 2
    elif dy==1:
        d = 3
    else:
        d=-1
    if d==-1:
        dx,dy = np.where(s[...,16]==1)[1] - juncs[j,0],np.where(s[...,16]==1)[0] - juncs[j,1]
        if dy==-1:
            d = 0
        elif dx==-1:
            d = 1
        elif dx==1:
            d = 2
        elif dy==1:
            d = 3
        else:
            d=-1
    if d!=-1:
        ith_dir = np.where([x==d for x in poten_dirs])[0][0]
    else:
        ith_dir = -1
    return j, ith_dir

def random_agent(walkable,n_mem=1,h_prob=5):
    pac_walktiles = walkable.copy()
    pac_walktiles[13:17,13:15]=0
    agent_pos=[[13,24]]
    agent_dir=[4]

    for step in tqdm(range(1,10**6)):
        candidate=[]
        ProbWeight=[]
        memory_ind = np.maximum(0,step-1-n_mem)
        candidate_dir=[]
        if np.random.rand()>0.95:
            agent_pos.append([13,24])
            agent_dir.append(4)
            continue
        
        #  dircode = {'down':0,'left':1,'right':2,'up':3,'nan':4}
        if agent_pos[-1][1] != 15 or agent_pos[-1][0] not in [0,27] :
            if pac_walktiles[agent_pos[-1][1]-1,agent_pos[-1][0]]==1:
                candidate.append([agent_pos[-1][0],agent_pos[-1][1]-1])
                candidate_dir.append(3)
                if candidate[-1] not in agent_pos[memory_ind:]:
                    ProbWeight.append(h_prob)
                else:
                    ProbWeight.append(1)
            if pac_walktiles[agent_pos[-1][1]+1,agent_pos[-1][0]]==1:
                candidate.append([agent_pos[-1][0],agent_pos[-1][1]+1])
                candidate_dir.append(0)
                if candidate[-1] not in agent_pos[memory_ind:]:
                    ProbWeight.append(h_prob)
                else:
                    ProbWeight.append(1)
            if pac_walktiles[agent_pos[-1][1],agent_pos[-1][0]-1]==1:
                candidate.append([agent_pos[-1][0]-1,agent_pos[-1][1]])
                candidate_dir.append(1)
                if candidate[-1] not in agent_pos[memory_ind:]:
                    ProbWeight.append(h_prob)
                else:
                    ProbWeight.append(1)
            if pac_walktiles[agent_pos[-1][1],agent_pos[-1][0]+1]==1:
                candidate.append([agent_pos[-1][0]+1,agent_pos[-1][1]])
                candidate_dir.append(2)
                if candidate[-1] not in agent_pos[memory_ind:]:
                    ProbWeight.append(h_prob)
                else:
                    ProbWeight.append(1)
        elif np.all(agent_pos[-1] == np.array([0,15])):
            candidate.append([27,15])
            candidate_dir.append(1)
            if candidate[-1] not in agent_pos[memory_ind:]:
                ProbWeight.append(h_prob)
            else:
                ProbWeight.append(1)
            candidate.append([1,15])
            candidate_dir.append(2)
            if candidate[-1] not in agent_pos[memory_ind:]:
                ProbWeight.append(h_prob)
            else:
                ProbWeight.append(1)
        elif np.all(agent_pos[-1] == np.array([27,15])):
            candidate.append([0,15])
            candidate_dir.append(2)
            if candidate[-1] not in agent_pos[memory_ind:]:
                ProbWeight.append(h_prob)
            else:
                ProbWeight.append(1)
            candidate.append([26,15])
            candidate_dir.append(1)
            if candidate[-1] not in agent_pos[memory_ind:]:
                ProbWeight.append(h_prob)
            else:
                ProbWeight.append(1)
        randomchoice = random.choices(np.arange(len(candidate)), weights=np.array(ProbWeight)/np.array(ProbWeight).sum(), k=1)[0]
        agent_pos.append(candidate[randomchoice])
        agent_dir.append(candidate_dir[randomchoice])
    return agent_pos, agent_dir
        

def getchunks(subject='omega',method='fastica',n_cp=32,seqlength=100, walkable=None,datapath=''):
    if subject=='omega' or subject=='detron':
        with open(os.path.join(datapath,f'PacmanPosSequence_{subject}.pkl'),'rb') as f:
            [ohe_states, classes] = pickle.load(f)
            
        pacpos = classes[ohe_states.argmax(-1)].squeeze()
        moving = np.where(np.abs(np.diff(pacpos,axis=0)).sum(1)>0)[0]
        pacpos = pacpos[moving]
    
        # chunk
        components = []
        pacpos_seqs = einops.rearrange(pacpos[:len(pacpos)-len(pacpos)%seqlength],'(n l) d->n l d',l=seqlength)
        seqmat = np.zeros((pacpos_seqs.shape[0],32,28))
        for i,seq in enumerate(pacpos_seqs):
            for pos in seq:
                if pos[0]>=0 and pos[0]<28 and pos[1]>=0 and pos[1]<32:
                    seqmat[i,pos[1],pos[0]]+=1
        seqs = seqmat[:,walkable==1]
    elif subject=='agent':
        agent_pos, agent_dir = random_agent(walkable,n_mem=1,h_prob=5)
        agent_pos = np.array(agent_pos)
        components = []
        agent_pos_seqs = einops.rearrange(agent_pos[:len(agent_pos)-len(agent_pos)%seqlength],'(n l) d->n l d',l=seqlength)
        seqmat = np.zeros((agent_pos_seqs.shape[0],32,28))
        for i,seq in enumerate(agent_pos_seqs):
            for pos in seq:
                if pos[0]>=0 and pos[0]<28 and pos[1]>=0 and pos[1]<32:
                    seqmat[i,pos[1],pos[0]]+=1
        seqs = seqmat[:,walkable==1]
    
    if method=='nmf':
        # decomp = NMF(n_components=n_cp,init='nndsvdar',max_iter=500,l1_ratio=0,)
        decomp = NMF(n_components=n_cp,init='nndsvdar',max_iter=500,l1_ratio=0,beta_loss='kullback-leibler',solver='mu')
        decomp.fit(seqs)
        pcs = decomp.components_
    elif method=='pca':
        decomp = PCA(n_components=n_cp)
        decomp.fit(seqs)
        pcs = decomp.components_
    elif method=='fastica':
        # K, W, S = fastica(seqs, n_components=n_cp, whiten='unit-variance')
        # pcs = W @ K
        ica = FastICA(n_components=n_cp)
        ica.fit(seqs)
        pcs = ica.mixing_.T  
    elif method=='dictlearn':
        decomp = MiniBatchDictionaryLearning(batch_size=50,
                    n_components=n_cp, transform_algorithm='lasso_lars', transform_alpha=0.1)
        decomp.fit(seqs)
        pcs = decomp.components_

    pcs[:,np.array([122, 123, 128, 129, 142, 143, 156, 157])] = pcs[:,114][:,np.newaxis] # asign weights to the ghost house tiles

    if method=='fluid_communities':
        G = create_graph_from_matrix(walkable)
        G.add_edge((15,27),(15,0))
        # communities = community.asyn_lpa_communities(G)
        communities = community.asyn_fluidc(G,k=n_cp)
        community_list = [list(community) for community in communities]
        pcs = []
        for ic,com in enumerate(community_list):
            tmp = np.zeros((32,28))
            for t in com:
                tmp[t[0],t[1]]+=1
            pcs.append(tmp[walkable==1])
        pcs = np.array(pcs)
    
    return pcs


def getdist(s_, walkable):
    # dists data
    junc_labels,junctions = assign_junction_labels(s_)
    juncs = np.flipud(np.array(junctions)).T
    yt,xt = np.where(walkable==1)

    G = create_graph_from_matrix(walkable)
    G.add_edge((15,0), (15,27))
    euclidist=[]
    manhdist=[]
    dijkdist=[]
    for junc in range(34):
        y_junc,x_junc = junctions[0][junc],junctions[1][junc]
        tmpmanh,tmpeucli,tmpdijk = [np.zeros(walkable.shape) for _ in range(3)]
        
        for x,y in zip(xt,yt):
            tmpmanh[y,x] = np.abs(y-y_junc)+np.abs(x-x_junc)
            tmpeucli[y,x] = np.sqrt((y-y_junc)**2+(x-x_junc)**2)
            tmpdijk[y,x] = nx.shortest_path_length(G, source=(y_junc,x_junc), target=(y,x))
        euclidist.append(tmpeucli)
        manhdist.append(tmpmanh)
        dijkdist.append(tmpdijk)

    eucli_dist = np.array(euclidist)
    dijk_dist = np.array(dijkdist)
    manh_dist = np.array(manhdist)

    edist = eucli_dist[:,yt,xt]
    ddist = dijk_dist[:,yt,xt]
    mdist = manh_dist[:,yt,xt]

    return edist,ddist,mdist



def random_agent(walkable,n_mem=1,h_prob=5):
    pac_walktiles = walkable.copy()
    pac_walktiles[13:17,13:15]=0
    agent_pos=[[13,24]]
    agent_dir=[4]

    for step in tqdm(range(1,10**6)):
        candidate=[]
        ProbWeight=[]
        memory_ind = np.maximum(0,step-1-n_mem)
        candidate_dir=[]
        if np.random.rand()>0.95:
            agent_pos.append([13,24])
            agent_dir.append(4)
            continue
        
        #  dircode = {'down':0,'left':1,'right':2,'up':3,'nan':4}
        if agent_pos[-1][1] != 15 or agent_pos[-1][0] not in [0,27] :
            if pac_walktiles[agent_pos[-1][1]-1,agent_pos[-1][0]]==1:
                candidate.append([agent_pos[-1][0],agent_pos[-1][1]-1])
                candidate_dir.append(3)
                if candidate[-1] not in agent_pos[memory_ind:]:
                    ProbWeight.append(h_prob)
                else:
                    ProbWeight.append(1)
            if pac_walktiles[agent_pos[-1][1]+1,agent_pos[-1][0]]==1:
                candidate.append([agent_pos[-1][0],agent_pos[-1][1]+1])
                candidate_dir.append(0)
                if candidate[-1] not in agent_pos[memory_ind:]:
                    ProbWeight.append(h_prob)
                else:
                    ProbWeight.append(1)
            if pac_walktiles[agent_pos[-1][1],agent_pos[-1][0]-1]==1:
                candidate.append([agent_pos[-1][0]-1,agent_pos[-1][1]])
                candidate_dir.append(1)
                if candidate[-1] not in agent_pos[memory_ind:]:
                    ProbWeight.append(h_prob)
                else:
                    ProbWeight.append(1)
            if pac_walktiles[agent_pos[-1][1],agent_pos[-1][0]+1]==1:
                candidate.append([agent_pos[-1][0]+1,agent_pos[-1][1]])
                candidate_dir.append(2)
                if candidate[-1] not in agent_pos[memory_ind:]:
                    ProbWeight.append(h_prob)
                else:
                    ProbWeight.append(1)
        elif np.all(agent_pos[-1] == np.array([0,15])):
            candidate.append([27,15])
            candidate_dir.append(1)
            if candidate[-1] not in agent_pos[memory_ind:]:
                ProbWeight.append(h_prob)
            else:
                ProbWeight.append(1)
            candidate.append([1,15])
            candidate_dir.append(2)
            if candidate[-1] not in agent_pos[memory_ind:]:
                ProbWeight.append(h_prob)
            else:
                ProbWeight.append(1)
        elif np.all(agent_pos[-1] == np.array([27,15])):
            candidate.append([0,15])
            candidate_dir.append(2)
            if candidate[-1] not in agent_pos[memory_ind:]:
                ProbWeight.append(h_prob)
            else:
                ProbWeight.append(1)
            candidate.append([26,15])
            candidate_dir.append(1)
            if candidate[-1] not in agent_pos[memory_ind:]:
                ProbWeight.append(h_prob)
            else:
                ProbWeight.append(1)
        randomchoice = random.choices(np.arange(len(candidate)), weights=np.array(ProbWeight)/np.array(ProbWeight).sum(), k=1)[0]
        agent_pos.append(candidate[randomchoice])
        agent_dir.append(candidate_dir[randomchoice])
    return agent_pos, agent_dir






















def recon_accuracy(recon_attnWM, recon_AMC, fms, s_,a_, model, configs, i_model=22, walkable=None,monkey='omega', return_results=False,l2attn_recon=None):
    gt_attn = get_allattn(model, s_, a_,softmax=False)
    rcst_corr=[]
    nep=[]
    wlp=[]
    obj_ind = np.concatenate((range(1,16),range(18,33)))
    feat_ind = np.concatenate((range(1,17),range(18,34)))
    for i in tqdm(range(s_.shape[0])):        
        if not np.all(np.isfinite(l2attn_recon[i])):
            continue
        non_emp_t = np.fliplr(np.array(np.where(deformat(s_[i])[...,feat_ind].sum(-1)>0)).T)
        non_emp_p = np.unique([coor2tokind(pos) for pos in non_emp_t])
        nep.append(non_emp_p)
        
        wl_t = np.fliplr(np.array(np.where(walkable==1)).T)
        wl_p = np.unique([coor2tokind(pos) for pos in wl_t])
        wlp.append(wl_p)
        
        rcst_corr.append(np.array([stats.spearmanr( l2attn_recon[i,0,non_emp_p-1],gt_attn[i,2,non_emp_p-1]).statistic,
                                   stats.spearmanr( l2attn_recon[i,1,non_emp_p-1],gt_attn[i,3,non_emp_p-1]).statistic]))
    rcst_corr = np.array(rcst_corr)
    if return_results is True:
        return rcst_corr,l2attn_recon, gt_attn,nep,wlp
    else:
        return rcst_corr


def recon_attn(recon_attnWM, recon_AMC, fms, s_,a_, l1attnW, l1mazecomp, 
               i_model=15,monkey='omega',walkable=None, scale=np.ones(2),
               l2attn_recon=None, datapath=''):
    
    obj_ind = np.concatenate((range(1,16),range(18,33)))
    feat_ind = np.concatenate((range(1,17),range(18,34)))
    
    X_feat = einops.rearrange((s_[...,feat_ind]),'b (h p1) (w p2) c-> b (h w) (p1 p2 c)', p1=2, p2=2)

    # l1attn_recon = deformat(torch.Tensor(
    #     ((deformat(X_feat)[np.newaxis,...] * l1attnW[:,np.newaxis,np.newaxis,:]).sum(-1) + l1mazecomp[:,np.newaxis,:])
    #     *scale.reshape(-1,1,1)).softmax(-1))
    l1attn_recon = deformat(torch.Tensor(
        ((deformat(X_feat)[np.newaxis,...] * l1attnW[:,np.newaxis,np.newaxis,:]).sum(-1) )
        *scale.reshape(-1,1,1)).softmax(-1))

    attn_recon = (l1attn_recon.sum(0)+l2attn_recon.sum(1))*0.25
    # attn_recon = (al.sum(0).sum(0)+l2attn_recon.sum(1))*0.25
    return attn_recon
# In[]
                
# In[]

def walkable2map(walkable_vec,walkable_loc,fill=0):
    map_mat = np.zeros((32,28))
    map_mat.fill(fill)
    map_mat[walkable_loc==1] = walkable_vec
    return  map_mat
# In[]
def attention_all(s_,a_,model):
    Ar_all=[]
    A_all=[]
    
    for i in tqdm(range(s_.shape[0])):
        dat1 = s_[i:i+1,...], a_[i:i+1].long()
        Ar,A_,A = generate_attnrollout_by_layer_and_head(model,dat1)
        A_all.append([*[A[0][0,i,0,1:] for i in range(A[0].shape[1])],
                      *[A[1][0,i,0,1:] for i in range(A[1].shape[1])]])
        Ar_all.append(Ar)
    return Ar_all,A_all
            







    








def _attn_tokens_to_crop(attn_tokens, configs):
    attn_tokens = np.asarray(attn_tokens)
    ker_h, ker_w = configs['ker_size']
    token_h = int(configs['H'] // ker_h)
    token_w = int(configs['W'] // ker_w)
    if attn_tokens.shape[-1] != token_h * token_w:
        raise ValueError(
            f'Expected {token_h * token_w} attention tokens, got {attn_tokens.shape[-1]}'
        )
    out = attn_tokens.reshape(*attn_tokens.shape[:-1], token_h, token_w)
    out = np.repeat(np.repeat(out, ker_h, axis=-2), ker_w, axis=-1)
    if configs['H'] < 36:
        pad = (36 - configs['H']) // 2
        pad_width = [(0, 0)] * out.ndim
        pad_width[-2] = (pad, pad)
        out = np.pad(out, pad_width)
    return out[..., 2:34, :]


def _spearman_stat_fast(x, y):
    if len(x) < 2:
        return np.nan
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = np.sqrt(np.sum(rx ** 2) * np.sum(ry ** 2))
    if denom == 0:
        return np.nan
    return np.sum(rx * ry) / denom


def _origin_l2_cls_attention(model, X):
    y_o = model.encode[0](emb_pe_cls(model, X))
    _, attn_o, _, _, _ = model.encode[1].attn(model.encode[1].norm1(y_o))
    return attn_o[:, :, 0, 1:]


def _surrogate_l2_cls_attention(model, X, mode):
    x, _, _ = replace_with_emptytiles_in_attn1(model, X, mode=mode)
    emb1 = emb_pe_cls(model, X)
    x = from_attn1_to_mlp1(model, x, emb1)
    _, attn, _, _, _ = from_mlp1_to_attn2(model, x)
    return attn[:, :, 0, 1:]


def _batch_surrogate_attention(model, X, mode, batch_size):
    out = []
    with torch.inference_mode():
        for start, end in tqdm(list(_batch_ranges(X.shape[0], batch_size))):
            out.append(deformat(_surrogate_l2_cls_attention(model, X[start:end], mode)))
    return np.concatenate(out, axis=0)


def _batch_origin_attention(model, s_, batch_size):
    out = []
    with torch.inference_mode():
        for start, end in tqdm(list(_batch_ranges(s_.shape[0], batch_size))):
            out.append(deformat(_origin_l2_cls_attention(model, s_[start:end])))
    return np.concatenate(out, axis=0)


def _attention_correlations(surrogate, origin, feat_masks, non_empty, configs):
    corr = np.empty((surrogate.shape[0], surrogate.shape[1]), dtype=np.float64)
    if non_empty is False:
        for i in range(surrogate.shape[0]):
            for h in range(surrogate.shape[1]):
                corr[i, h] = _spearman_stat_fast(surrogate[i, h], origin[i, h])
        return corr

    surrogate_map = _attn_tokens_to_crop(surrogate, configs)
    origin_map = _attn_tokens_to_crop(origin, configs)
    for i in range(surrogate.shape[0]):
        mask = feat_masks[i]
        for h in range(surrogate.shape[1]):
            corr[i, h] = _spearman_stat_fast(
                surrogate_map[i, h][mask].ravel(),
                origin_map[i, h][mask].ravel(),
            )
    return corr


def _shuffle_pacman_channels(s_):
    out = s_.clone()
    shufind = torch.randperm(s_.shape[0], device=s_.device)
    out[..., [16, 33]] = out[shufind, ...][..., [16, 33]]
    return out


def _shuffle_pacman_within_junction(s_):
    junction_labels, _ = assign_junction_labels(s_)
    out = s_.clone()
    for junc in np.unique(junction_labels):
        junction_ind_np = np.where(junction_labels == junc)[0]
        if len(junction_ind_np) == 0:
            continue
        junction_ind = torch.as_tensor(junction_ind_np, dtype=torch.long, device=s_.device)
        shufind = junction_ind[torch.randperm(len(junction_ind), device=s_.device)]
        target = torch.sort(shufind).values
        out[target, ..., 16] = s_[shufind, ..., 16]
        out[target, ..., 33] = s_[shufind, ..., 33]
    return out


def manipulation_experiments_batched(s_, a_, model, non_empty=False, configs=None, batch_size=64):
    if non_empty and configs is None:
        raise ValueError('configs is required when non_empty=True')
    was_training = model.training
    model.eval()
    feat_ind = np.concatenate((range(1, 17), range(18, 34)))
    s_np = deformat(s_)
    feat_masks = s_np[..., feat_ind].sum(-1) > 0

    try:
        print('manipulation origin')
        origin = _batch_origin_attention(model, s_, batch_size)

        print('manipulation removeall')
        removeall = _batch_surrogate_attention(model, s_, 'removeall', batch_size)
        corr_removeall = _attention_correlations(removeall, origin, feat_masks, non_empty, configs)

        print('manipulation keeppacman')
        keeppacman = _batch_surrogate_attention(model, s_, 'keeppacman', batch_size)
        corr_keeppacman = _attention_correlations(keeppacman, origin, feat_masks, non_empty, configs)

        print('manipulation shufflepacman')
        s_shufflepacman = _shuffle_pacman_channels(s_)
        shufflepacman = _batch_surrogate_attention(model, s_shufflepacman, 'keeppacman', batch_size)
        corr_shufflepacman = _attention_correlations(shufflepacman, origin, feat_masks, non_empty, configs)

        print('manipulation isolatecls')
        isolatecls = _batch_surrogate_attention(model, s_, 'isolatecls', batch_size)
        corr_isolatecls = _attention_correlations(isolatecls, origin, feat_masks, non_empty, configs)

        print('manipulation juncpacman')
        s_juncpacman = _shuffle_pacman_within_junction(s_)
        juncpacman = _batch_surrogate_attention(model, s_juncpacman, 'keeppacman', batch_size)
        corr_juncpacman = _attention_correlations(juncpacman, origin, feat_masks, non_empty, configs)
    finally:
        if was_training:
            model.train()

    return corr_removeall, corr_keeppacman, corr_shufflepacman, corr_juncpacman, corr_isolatecls




            
# In[]
def _batched_attnrollout_for_samples(model, s_, a_, smpl_inds, batch_size=128):
    smpl_inds = np.asarray(smpl_inds, dtype=int)
    if smpl_inds.size == 0:
        return np.empty((0, 0))

    was_training = model.training
    model.eval()
    rollout_batches = []
    try:
        with torch.inference_mode():
            for start in range(0, len(smpl_inds), batch_size):
                end = min(start + batch_size, len(smpl_inds))
                idx = torch.as_tensor(smpl_inds[start:end], dtype=torch.long, device=s_.device)
                dat1 = s_.index_select(0, idx), a_.index_select(0, idx).long()
                _, _ = model(dat1, register_hook=True)
                A = [deformat(blk.attn.get_attention_map()) for blk in model.encode]
                A_tilde = [
                    np.mean(x, axis=1) * 0.5
                    + np.repeat(np.eye(x.shape[-1])[np.newaxis, :, :] * 0.5, x.shape[0], axis=0)
                    for x in A
                ]
                A_tilde.reverse()
                rollout = np.array([
                    reduce(np.dot, [x[i, :, :] for x in A_tilde])[0, 1:]
                    for i in range(A_tilde[0].shape[0])
                ])
                rollout_batches.append(rollout)
    finally:
        if was_training:
            model.train()
    return np.concatenate(rollout_batches, axis=0)


def _pacman_xy_from_state(state):
    y, x = np.where(state[..., np.array(33)] == 1)
    if len(x) != 1:
        raise ValueError(f'Expected one pacman tile, got {len(x)}')
    return int(x[0]), int(y[0])


HUMAN_MODEL_NONMAZE_CHANNELS = np.r_[np.arange(1, 17), np.arange(18, 34)]
HUMAN_MODEL_PACMAN_CHANNELS = (16, 33)


def _human_model_pacman_xys(state):
    """Return both frame-specific Pac-Man positions in attention-map coordinates."""
    pacman_xys = set()
    for channel in HUMAN_MODEL_PACMAN_CHANNELS:
        y, x = np.where(state[..., channel] == 1)
        if len(x) != 1:
            raise ValueError(
                f'Expected one Pac-Man tile in channel {channel}, got {len(x)}'
            )
        # The model input omits two maze rows above and below the attention map.
        pacman_xys.add((int(x[0]), int(y[0]) + 2))
    return pacman_xys


def _human_model_candidate_tiles(state):
    """Return non-maze, non-Pac-Man tile coordinates in attention-map coordinates."""
    nonmaze = np.pad(
        state[..., HUMAN_MODEL_NONMAZE_CHANNELS],
        ((2, 2), (0, 0), (0, 0)),
    )
    candidate_mask = np.any(nonmaze == 1, axis=-1)
    pacman_xys = _human_model_pacman_xys(state)
    for x, y in pacman_xys:
        if not candidate_mask[y, x]:
            raise ValueError(
                f'Pac-Man coordinate {(x, y)} is not represented in the non-maze map'
            )
        candidate_mask[y, x] = False
    candidate_xys = {
        (int(x), int(y))
        for y, x in zip(*np.where(candidate_mask))
    }
    return candidate_mask, candidate_xys, pacman_xys


def _align_human_responses_by_sample(human_sel_tiles, human_sampleindices):
    if len(human_sel_tiles) != len(human_sampleindices):
        raise ValueError('Each human response list must have a matching sample-index list')
    if not human_sel_tiles:
        raise ValueError('No human response lists were supplied')

    response_by_sample = []
    reference_samples = None
    reference_set = None
    for participant, (responses, sampleindices) in enumerate(zip(human_sel_tiles, human_sampleindices)):
        sampleindices = [int(sampleindex) for sampleindex in sampleindices]
        if len(responses) != len(sampleindices):
            raise ValueError(
                f'Participant {participant} has {len(responses)} responses but '
                f'{len(sampleindices)} sample indices'
            )
        if len(set(sampleindices)) != len(sampleindices):
            raise ValueError(f'Participant {participant} has duplicate sample indices')

        sample_set = set(sampleindices)
        if reference_samples is None:
            reference_samples = sampleindices
            reference_set = sample_set
        elif sample_set != reference_set:
            missing = sorted(reference_set - sample_set)
            extra = sorted(sample_set - reference_set)
            raise ValueError(
                f'Participant {participant} does not contain the reference sample set; '
                f'missing={missing}, extra={extra}'
            )
        response_by_sample.append(dict(zip(sampleindices, responses)))

    aligned = [
        [response_lookup[sampleindex] for sampleindex in reference_samples]
        for response_lookup in response_by_sample
    ]
    return np.asarray(reference_samples, dtype=int), aligned


def _human_model_valid_choice_set(tile_choices, candidate_xys):
    choices = set()
    for tile in tile_choices:
        if len(tile) != 2:
            raise ValueError(f'Human tile choice must contain x and y coordinates, got {tile!r}')
        x, y = (int(tile[0]), int(tile[1]))
        if (x, y) in candidate_xys:
            choices.add((x, y))
    return sorted(choices)


def _human_jaccard_matrix(tile_groups):
    jac_sim = np.zeros((len(tile_groups), len(tile_groups)))
    for i in range(len(tile_groups)):
        for j in range(len(tile_groups)):
            if i != j:
                corr = [jaccard_similarity(set(x), set(y)) for x, y in zip(tile_groups[i], tile_groups[j])]
                jac_sim[i, j] = np.mean(corr)
    return jac_sim


def _human_distance_rows(tile_groups, eyex, eyey, df_index, board_inds, smpl_inds, n_tiles_eye):
    df_lookup = {v: i for i, v in enumerate(df_index)}
    dist_h = []
    fpt = 25
    for i, s_i in enumerate(smpl_inds):
        key = board_inds[s_i][1]
        if key not in df_lookup:
            raise KeyError(f'Board index {key} is missing from df_index')
        vector_ind = df_lookup[key]
        if vector_ind - n_tiles_eye * fpt < 0:
            print('hh')
            continue
        eyes_ = sample_eyes(eyex, eyey, vector_ind + 25, n_tiles_eye, 'monkey')
        if eyes_ is None:
            print('hh2')
            continue

        dist_h.append([
            cdist(np.stack(tile_xys[i]), eyes_, 'euclidean').min(0).mean()
            for tile_xys in tile_groups
        ])
    return dist_h






def human_rating_accuracy_match_size_twoframe_nonmaze_pacman_excluded(
        human_sel_tiles, human_sampleindices, eyex, eyey, df_index, model, configs,
        s_, a_, board_inds, n_tiles_eye=3, rollout_batch_size=128, random_seed=20260823):
    """Match human, model, and random selections under the revised human-model policy."""
    sampleindices, aligned_human_tiles = _align_human_responses_by_sample(
        human_sel_tiles, human_sampleindices
    )
    states_cpu = deformat(s_)
    if np.any(sampleindices < 0) or np.any(sampleindices >= len(states_cpu)):
        raise ValueError('Human sample indices are outside the available game-state range')

    retained_sampleindices = []
    retained_human_tiles = [[] for _ in aligned_human_tiles]
    retained_candidate_masks = []
    dropped_insufficient_candidates = []
    dropped_empty_human_choices = []

    for response_index, sampleindex in enumerate(sampleindices):
        candidate_mask, candidate_xys, _ = _human_model_candidate_tiles(states_cpu[sampleindex])
        cleaned_choices = [
            _human_model_valid_choice_set(participant_choices[response_index], candidate_xys)
            for participant_choices in aligned_human_tiles
        ]
        if any(len(choices) == 0 for choices in cleaned_choices):
            dropped_empty_human_choices.append(int(sampleindex))
            continue
        if max(len(choices) for choices in cleaned_choices) > len(candidate_xys):
            dropped_insufficient_candidates.append(int(sampleindex))
            continue

        retained_sampleindices.append(int(sampleindex))
        retained_candidate_masks.append(candidate_mask)
        for participant, choices in enumerate(cleaned_choices):
            retained_human_tiles[participant].append(choices)

    if not retained_sampleindices:
        raise ValueError('No human-model samples remain after applying the selection policy')

    retained_sampleindices = np.asarray(retained_sampleindices, dtype=int)
    rollouts = _batched_attnrollout_for_samples(
        model, s_, a_, retained_sampleindices, batch_size=rollout_batch_size
    )
    rng = np.random.default_rng(random_seed)
    heatmap_rng = np.random.default_rng(random_seed + 1)
    model_attn = [[] for _ in retained_human_tiles]
    random_attn = [[] for _ in retained_human_tiles]
    n_sub = len(retained_human_tiles)
    heatmap_human_model_sum = np.zeros(n_sub)
    heatmap_human_random_sum = np.zeros(n_sub)
    heatmap_model_random_sum = 0.0
    heatmap_pair_count = 0
    similarity_boxplot_values = {
        'human_human': [],
        'human_model': [],
        'human_random': [],
    }
    similarity_boxplot_statewise = {
        'human_human': [],
        'human_model': [],
        'human_random': [],
    }

    for response_index, (rollout, candidate_mask) in enumerate(zip(rollouts, retained_candidate_masks)):
        rollout_map = attn_reshape(rollout, configs)
        if rollout_map.shape != candidate_mask.shape:
            raise ValueError(
                f'Attention-map shape {rollout_map.shape} does not match candidate-mask shape '
                f'{candidate_mask.shape}'
            )
        candidate_indices = np.flatnonzero(candidate_mask.ravel())
        ranked_candidates = candidate_indices[np.argsort(rollout_map.ravel()[candidate_indices])]
        model_choices_by_size = {}
        state_human_human = []
        state_human_model = []
        state_human_random = []

        for participant, human_choices in enumerate(retained_human_tiles):
            topn = len(human_choices[response_index])
            if topn not in model_choices_by_size:
                selected_indices = ranked_candidates[-topn:]
                model_choices_by_size[topn] = [
                    (int(x), int(y))
                    for y, x in zip(*np.unravel_index(selected_indices, rollout_map.shape))
                ]
            random_indices = rng.choice(candidate_indices, size=topn, replace=False)
            model_attn[participant].append(model_choices_by_size[topn])
            random_attn[participant].append([
                (int(x), int(y))
                for y, x in zip(*np.unravel_index(random_indices, rollout_map.shape))
            ])

        for focal_participant, focal_choices in enumerate(retained_human_tiles):
            focal_set = set(focal_choices[response_index])
            for partner_participant, partner_choices in enumerate(retained_human_tiles):
                if focal_participant == partner_participant:
                    continue
                topn = len(partner_choices[response_index])
                model_set = set(model_choices_by_size[topn])
                random_indices = heatmap_rng.choice(candidate_indices, size=topn, replace=False)
                random_set = {
                    (int(x), int(y))
                    for y, x in zip(*np.unravel_index(random_indices, rollout_map.shape))
                }
                human_human_similarity = jaccard_similarity(
                    focal_set, set(partner_choices[response_index])
                )
                human_model_similarity = jaccard_similarity(focal_set, model_set)
                human_random_similarity = jaccard_similarity(focal_set, random_set)
                heatmap_human_model_sum[focal_participant] += human_model_similarity
                heatmap_human_random_sum[focal_participant] += human_random_similarity
                heatmap_model_random_sum += jaccard_similarity(model_set, random_set)
                heatmap_pair_count += 1
                state_human_human.append(human_human_similarity)
                state_human_model.append(human_model_similarity)
                state_human_random.append(human_random_similarity)

        for key, values in [
                ('human_human', state_human_human),
                ('human_model', state_human_model),
                ('human_random', state_human_random),
        ]:
            similarity_boxplot_values[key].extend(values)
            similarity_boxplot_statewise[key].append(float(np.mean(values)))

    tile_groups = retained_human_tiles + model_attn + random_attn
    jac_sim = _human_jaccard_matrix(tile_groups)
    heatmap_similarity = np.zeros((n_sub + 2, n_sub + 2))
    heatmap_similarity[:n_sub, :n_sub] = jac_sim[:n_sub, :n_sub]
    per_focal_pair_count = len(retained_sampleindices) * (n_sub - 1)
    if per_focal_pair_count == 0 or heatmap_pair_count == 0:
        raise ValueError('No partner-matched comparisons are available for the human-model heatmap')
    heatmap_similarity[:n_sub, n_sub] = heatmap_human_model_sum / per_focal_pair_count
    heatmap_similarity[n_sub, :n_sub] = heatmap_similarity[:n_sub, n_sub]
    heatmap_similarity[:n_sub, n_sub + 1] = heatmap_human_random_sum / per_focal_pair_count
    heatmap_similarity[n_sub + 1, :n_sub] = heatmap_similarity[:n_sub, n_sub + 1]
    heatmap_similarity[n_sub, n_sub + 1] = heatmap_model_random_sum / heatmap_pair_count
    heatmap_similarity[n_sub + 1, n_sub] = heatmap_similarity[n_sub, n_sub + 1]
    dist_h = _human_distance_rows(
        tile_groups, eyex, eyey, df_index, board_inds, retained_sampleindices, n_tiles_eye
    )
    metadata = {
        'version': 4,
        'policy': 'twoframe_nonmaze_pacman_excluded_match_size',
        'heatmap_policy': 'focal_human_vs_partner_size_matched_model_or_random',
        'nonmaze_channels': HUMAN_MODEL_NONMAZE_CHANNELS.tolist(),
        'pacman_channels_excluded': list(HUMAN_MODEL_PACMAN_CHANNELS),
        'random_selection_replacement': False,
        'random_seed': int(random_seed),
        'heatmap_random_seed': int(random_seed + 1),
        'n_input_samples': int(len(sampleindices)),
        'n_retained_samples': int(len(retained_sampleindices)),
        'dropped_insufficient_candidate_samples': dropped_insufficient_candidates,
        'dropped_empty_human_choice_samples': dropped_empty_human_choices,
    }
    similarity_boxplot = {
        'value_definition': (
            'directed focal-human/partner-human statewise Jaccard comparisons; '
            'model and random set sizes match the partner human'
        ),
        'human_human': np.asarray(similarity_boxplot_values['human_human']),
        'human_model': np.asarray(similarity_boxplot_values['human_model']),
        'human_random': np.asarray(similarity_boxplot_values['human_random']),
        'statewise': {
            key: np.asarray(values)
            for key, values in similarity_boxplot_statewise.items()
        },
    }
    return dist_h, jac_sim, heatmap_similarity, similarity_boxplot, retained_sampleindices, metadata

# In[]
def attn_baseline(model,X,linearized_model=False):
    if linearized_model is False:
        B,H,W,D = X.shape
        rearrange = model.to_patch_embedding[0]
        X = rearrange(X)
        W_emb = model.to_patch_embedding[1].weight
        patch_init_dim = X.shape[-1]
        
        X_wall = X[:,:,torch.arange(0,patch_init_dim,17)]
        W_wall = W_emb[:,torch.arange(0,patch_init_dim,17)]
        
        act_token = model.act_token.expand(B, -1, -1)
        pe = model.input_pos_emb.expand(B, -1, -1)
        
        # wp_emb = X_wall @ W_wall.T + pe + model.encode[0].norm1.bias
        wp_emb = X_wall @ W_wall.T + pe
        
        W_qkv = model.encode[0].attn.qkv.weight
        
        b_attn = [[] for i in range(model.num_heads)]
    
        qkv_dim = model.patch_emb_dim//model.num_heads
        for i in range(model.num_heads):
            b_attn[i] = deformat(act_token.view(-1,1).T @ W_qkv[i*qkv_dim:(i+1)*qkv_dim,:].T 
                              @ W_qkv[(i+model.num_heads) * qkv_dim:(i+model.num_heads+1)*qkv_dim,:]
                              @ wp_emb.transpose(2,1)).squeeze()
            
    elif linearized_model is True:
        B,H,W,D = X.shape
        lnparas = model.encode[0].LNparas['0']
        miu = lnparas[0].data
        std = lnparas[1].data
        ln_w = lnparas[2].data
        ln_b = lnparas[3].data
        
        rearrange = model.to_patch_embedding[0]
        X = rearrange(X)
        W_emb = model.to_patch_embedding[1].weight
        patch_init_dim = X.shape[-1]
        
        X_wall = X[:,:,torch.arange(0,patch_init_dim,17)]
        W_wall = W_emb[:,torch.arange(0,patch_init_dim,17)]
        
        act_token = (model.act_token.expand(B, -1, -1)-miu)/std*ln_w+ln_b
        
        pe = model.input_pos_emb.expand(B, -1, -1)
        # wp_emb = X_wall @ W_wall.T + pe + model.encode[0].norm1.bias
        wp_emb = (X_wall @ W_wall.T + pe - miu)/std*ln_w+ln_b
        W_qkv = model.encode[0].attn.qkv.weight
        b_attn = [[] for i in range(model.num_heads)]
        
        qkv_dim = model.patch_emb_dim//model.num_heads
        for i in range(model.num_heads):
            b_attn[i] = deformat(act_token.view(-1,1).T @ W_qkv[i*qkv_dim:(i+1)*qkv_dim,:].T 
                              @ W_qkv[(i+model.num_heads) * qkv_dim:(i+model.num_heads+1)*qkv_dim,:]
                              @ wp_emb.transpose(2,1)).squeeze()

    return b_attn
    
def feat_attn(model,X,linearized_model=False):
    B,H,W,D = X.shape
    rearrange = model.to_patch_embedding[0]
    X = rearrange(X)
    W_emb = model.to_patch_embedding[1].weight
    patch_init_dim = X.shape[-1]
    featind = np.array([x for x in range(patch_init_dim) if x not in np.arange(0,patch_init_dim,17)])
    X_feat = X[...,torch.Tensor(featind).long()]
    
        
    if linearized_model is False:

        W_feat = W_emb[:,torch.Tensor(featind).long()]
        f_emb = X_feat @ W_feat.T
        
        W_qkv = model.encode[0].attn.qkv.weight
        qkv_dim = model.patch_emb_dim//model.num_heads
        
        act_token = model.act_token.expand(B, -1, -1)
        f_attn = [[] for i in range(model.num_heads)]
        for i in range(model.num_heads):
            f_attn[i] = deformat(act_token.view(-1,1).T @ W_qkv[i*qkv_dim:(i+1)*qkv_dim,:].T 
                              @ W_qkv[(i+model.num_heads) * qkv_dim:(i+model.num_heads+1)*qkv_dim,:]
                              @ f_emb.transpose(2,1)).squeeze()
            
    elif linearized_model is True:
        lnparas = model.encode[0].LNparas['0']
        miu = lnparas[0].data
        std = lnparas[1].data
        ln_w = lnparas[2].data
        ln_b = lnparas[3].data
        
        W_feat = W_emb[:,torch.Tensor(featind).long()] * ln_w.view(-1,1) /std
        f_emb = X_feat @ W_feat.T

        W_qkv = model.encode[0].attn.qkv.weight
        qkv_dim = model.patch_emb_dim//model.num_heads
        
        act_token = (model.act_token.expand(B, -1, -1)-miu)/std*ln_w+ln_b
        f_attn = [[] for i in range(model.num_heads)]
        for i in range(model.num_heads):
            f_attn[i] = deformat(act_token.view(-1,1).T @ W_qkv[i*qkv_dim:(i+1)*qkv_dim,:].T 
                              @ W_qkv[(i+model.num_heads) * qkv_dim:(i+model.num_heads+1)*qkv_dim,:]
                              @ f_emb.transpose(2,1)).squeeze()
    return f_attn

def attn_ker_feat(model):
    norm = model.encode[0].norm1
    W_emb = model.to_patch_embedding[1].weight
    patch_init_dim = W_emb.shape[-1]
    featind = np.array([x for x in range(patch_init_dim) if x not in np.arange(0,patch_init_dim,17)])
    W_feat = W_emb[:,torch.Tensor(featind).long()]

    W_qkv = model.encode[0].attn.qkv.weight
    qkv_dim = model.patch_emb_dim//model.num_heads
    
    act_token = model.act_token.expand(1, -1, -1)
    ker_attn = [[] for i in range(model.num_heads)]
    for i in range(model.num_heads):
        # ker_attn[i] = deformat(act_token.view(-1,1).T @ W_qkv[i*qkv_dim:(i+1)*qkv_dim,:].T 
        #                   @ W_qkv[(i+model.num_heads) * qkv_dim:(i+model.num_heads+1)*qkv_dim,:]
        #                   @ W_feat).squeeze()
        ker_attn[i] = deformat(norm(act_token).view(-1,1).T @ W_qkv[i*qkv_dim:(i+1)*qkv_dim,:].T 
                          @ W_qkv[(i+model.num_heads) * qkv_dim:(i+model.num_heads+1)*qkv_dim,:]
                          @ (W_feat*norm.weight.view(-1,1))).squeeze()
        
    return ker_attn

def attn_ker_feat_linearizedLN(model):
    l1 = model.encode[0]
    miu = l1.LNparas['0'][0].data
    std = l1.LNparas['0'][1].data
    weight = l1.LNparas['0'][2].data
    bias = l1.LNparas['0'][3].data
    
    W_emb = model.to_patch_embedding[1].weight
    patch_init_dim = W_emb.shape[-1]
    featind = np.array([x for x in range(patch_init_dim) if x not in np.arange(0,patch_init_dim,17)])
    W_feat = W_emb[:,torch.Tensor(featind).long()]
    
    W_qkv = model.encode[0].attn.qkv.weight
    qkv_dim = model.patch_emb_dim//model.num_heads
    
    act_token = model.act_token.expand(1, -1, -1)
    ker_attn = [[] for i in range(model.num_heads)]
    for i in range(model.num_heads):
        # ker_attn[i] = deformat(act_token.view(-1,1).T @ W_qkv[i*qkv_dim:(i+1)*qkv_dim,:].T 
        #                   @ W_qkv[(i+model.num_heads) * qkv_dim:(i+model.num_heads+1)*qkv_dim,:]
        #                   @ W_feat).squeeze()
        ker_attn[i] = deformat(((act_token-miu)/std*weight+bias).view(-1,1).T @ W_qkv[i*qkv_dim:(i+1)*qkv_dim,:].T 
                          @ W_qkv[(i+model.num_heads) * qkv_dim:(i+model.num_heads+1)*qkv_dim,:]
                          @ (W_feat*weight.view(-1,1)/std)).squeeze()
        
    return ker_attn
    
def emb_pe(model,X):
    B,H,W,D = X.shape
    x = model.to_patch_embedding(X)
    x = x + model.input_pos_emb.expand(B, -1, -1)
    return x

def emb_pe_cls(model,X):
    B,H,W,D = X.shape
    x = emb_pe(model,X)
    act_token = model.act_token.expand(B, -1, -1)
    x = torch.cat((act_token, x), dim=1)
    return x

def attn_with_emb(model_block,x):
    x = model_block.norm1(x)
    y, attn, q, k, v = model_block.attn(x)
    return y, attn, q, k, v

def from_in_to_attn1(model,x):
    B,H,W,D = x.shape
    x = emb_pe_cls(model, x)
    x = model.encode[0].norm1(x)
    y, attn, q, k, v = model.encode[0].attn(x)
    return y, attn, q, k, v

def from_in_to_mlp1(model,x):
    B,H,W,D = x.shape
    x = emb_pe_cls(model, x)
    x = model.encode[0](x)
    return x

def replace_with_emptytiles_in_attn1(model,x,mode='keeppacman'): 
    x_surrogate = x.clone()
    if mode=='keeppacman':
        x_surrogate[...,1:16]=0
        x_surrogate[...,18:33]=0
    elif mode=='removeall':
        x_surrogate[...,1:17]=0
        x_surrogate[...,18:]=0
    elif mode=='isolatecls':
        x_surrogate[...,1:16]=0
        x_surrogate[...,18:33]=0
        x_0 = x.clone()
        x_0[...,1:17]=0
        x_0[...,18:]=0
    elif mode=='pacandcrowd':
        x_surrogate[...,1:16]=0
        x_surrogate[...,18:33]=0
        
    
    emb0 = emb_pe_cls(model,x_surrogate)
    emb1 = emb_pe_cls(model,x)
    
    B, N, C = emb0.shape
    emb0 = model.encode[0].norm1(emb0)
    emb1 = model.encode[0].norm1(emb1)
    _,_,q0, k0, v0 = model.encode[0].attn(emb0)
    _,_,q1, k1, v1 = model.encode[0].attn(emb1)

    # attn=[]
    # for i_patch in range(q1.shape[2]):
    #     q1_tmp = q1[:,:,i_patch:i_patch+1,:]
    #     k1_tmp = k0.clone()
    #     k1_tmp[:,:,i_patch,:] = k1[:,:,i_patch,:]
    #     attn.append((q1_tmp.float() @ k1_tmp.float().transpose(-2, -1)) * model.encode[0].attn.scale)
    # attn = einops.rearrange(torch.stack(attn).squeeze(),'p_to b h p_from->b h p_to p_from')
    # attn = attn.softmax(dim=-1)
    
    q1k0 = q1 @ k0.transpose(-2, -1)
    q1k1 = q1 @ k1.transpose(-2, -1) # batch*head*to*from
    
    for i in range(0, q1k1.shape[-1]):
        q1k0[...,i,i] = q1k1[...,i,i]
        if mode=='pacandcrowd':
            try:
                q1k0[...,i,i+1] = q1k1[...,i,i+1]
            except:
                1
            try:
                q1k0[...,i,i-1] = q1k1[...,i,i-1]
            except:
                1
            try:
                q1k0[...,i,i+14] = q1k1[...,i,i+14]
            except:
                1
            try:
                q1k0[...,i,i-14] = q1k1[...,i,i-14]
            except:
                1
                
    if mode=='isolatecls':
        emb_null = emb_pe_cls(model,x_0)
        emb_null = model.encode[0].norm1(emb_null)
        _,_,qn, kn, vn = model.encode[0].attn(emb0)
        qnkn = qn @ kn.transpose(-2, -1)
        q1k0[...,i:i+1,:] = qnkn[...,i:i+1,:]
        
    attn = (q1k0 * model.encode[0].attn.scale).softmax(dim=-1)
    # a_v = []
    # for i_patch in range(q1.shape[2]):
    #     attn_tmp = attn[:,:,i_patch:i_patch+1,:]
    #     v1_tmp = v0.clone()
    #     v1_tmp[:,:,i_patch,:] = v1[:,:,i_patch,:]
    #     a_v.append(attn_tmp @ v1_tmp)
    # a_v = einops.rearrange(torch.stack(a_v).squeeze(),'p b h d->b h p d')
    
    a_v = attn @ v0 # dimensions of v0: batch, head, patch, hiddim
    for i in range(1,q1k1.shape[-1]):
        temp_v = v0.clone()
        temp_v[:,:,i:i+1,:] = v1[:,:,i:i+1,:]
        if mode=='pacandcrowd':
            try:
                temp_v[:,:,i+1:i+2,:] = v1[:,:,i+1:i+2,:]
            except:
                1
            try:
                temp_v[:,:,i-1:i,:] = v1[:,:,i-1:i,:]
            except:
                1
            try:
                temp_v[:,:,i+14:i+15,:] = v1[:,:,i+14:i+15,:]
            except:
                1
            try:
                temp_v[:,:,i-14:i-13,:] = v1[:,:,i-14:i-13,:]
            except:
                1
        a_v[:,:,i:i+1,:] = attn[:,:,i:i+1,:]@temp_v
    if mode=='isolatecls':
        a_v[:,:,0:1,:] = attn[:,:,0:1,:]@vn
    
    x = a_v.transpose(1, 2).reshape(B, N, C)
    x = model.encode[0].attn.proj(x)
    x = model.encode[0].attn.proj_drop(x)
    
    return x, attn, a_v

def from_attn1_to_mlp1(model,x,x_res):
    # x = x + model.encode[0].drop_path(x)
    x = x+x_res
    x2 = model.encode[0].norm2(x)
    # x = x + model.encode[0].drop_path(model.encode[0].mlp(x2))
    x = x + model.encode[0].mlp(x2)
    return x

def from_mlp1_to_attn2(model,x):
    x = model.encode[1].norm1(x)
    y,attn,q,k,v = model.encode[1].attn(x)
    return y,attn,q,k,v 
    
def turn_ker_into_patches(ker,configs):
    if type(ker)==list:
        ker=np.array(ker)
    n_heads = ker.shape[0]
    patchsize = configs['ker_size']
    n_frame = ker.shape[1]//patchsize[0]//patchsize[1]//(17-1)
    ker_decomp=[[] for _ in range(n_frame)]
    for i in range(16):
        for j in range(n_frame):
            ker_decomp[j].append(ker[:,np.arange(i+j*16,ker.shape[1],16*n_frame)])
    return np.array(ker_decomp)


# In[]
def create_graph_from_matrix(matrix):
    rows, cols = matrix.shape
    G = nx.Graph()
    
    for r in range(rows):
        for c in range(cols):
            if matrix[r][c] == 1:  # Only consider walkable areas
                # Add the current node if not already added
                if (r, c) not in G:
                    G.add_node((r, c))
                
                # Check all four possible directions (up, down, left, right)
                if r > 0 and matrix[r-1][c] == 1:
                    G.add_edge((r, c), (r-1, c))
                if r < rows - 1 and matrix[r+1][c] == 1:
                    G.add_edge((r, c), (r+1, c))
                if c > 0 and matrix[r][c-1] == 1:
                    G.add_edge((r, c), (r, c-1))
                if c < cols - 1 and matrix[r][c+1] == 1:
                    G.add_edge((r, c), (r, c+1))
    return G
# In[]
def recon_l2attn_multilinear(recon_attnWM, recon_AMC, model_paras, s_,a_, walkable=None,weight_decrease='power'):
    n_heads = np.asarray(recon_AMC[0]).shape[-2]
    n_patches = np.asarray(recon_AMC[0]).shape[-1]
    rcst = np.full((s_.shape[0], n_heads, n_patches), np.nan, dtype=float)
    feat_ind = np.concatenate((range(1,17),range(18,34)))
    obj_ind = np.concatenate((range(1,16),range(18,33)))
    w = np.array(model_paras).squeeze()
    for i in tqdm(range(s_.shape[0])):
        n_ovl = einops.rearrange(s_[i][...,feat_ind].sum(-1),'(h p1) (w p2)-> (h w) (p1 p2)', p1=2, p2=2) - 1
        n_ovl[n_ovl<0]=0
        n_ovl = deformat(n_ovl.sum(-1))
        
        j, ith_dir = find_dir(deformat(s_[i]), walkable)
        if ith_dir == -1:
            continue

        wm = np.array([np.stack([walkable2map(recon_attnWM[j][ith_dir][h,:,i],walkable) for i in range(30)],axis=-1) for h in range(2)])
        objattn = deformat(s_[i])[np.newaxis,...,obj_ind]*wm
        mc = recon_AMC[j][ith_dir, :, :]
        if weight_decrease=='power':
            recon_attn = einops.rearrange( (einops.rearrange(objattn,'head (nh h) (nw w) feat -> head nh nw feat (h w)', h=2,w=2).sum(-2).sum(-1))
                      , 'h nh nw->h (nh nw)')*w[:,0].reshape(-1,1)*w[:,1].reshape(-1,1)**n_ovl.reshape(1,-1) + mc
        elif weight_decrease=='linear':
            recon_attn = einops.rearrange( (einops.rearrange(objattn,'head (nh h) (nw w) feat -> head nh nw feat (h w)', h=2,w=2).sum(-2).sum(-1))
                      , 'h nh nw->h (nh nw)')*(w[:,0].reshape(-1,1)-w[:,1].reshape(-1,1)*n_ovl.reshape(1,-1)) + mc

        rcst[i] = recon_attn
    return rcst


def p_gaze(d, sigma=3):
    return np.exp(-d**2/2/sigma**2)
    
def gaussian_basis(x, mu, sigma):
    return np.exp(-0.5 * ((x - mu) / sigma)**2)

def feat_mean_1stlayer_attn(feat_ind,X,attn,head=0):
    
    ww =[]
    for fi in feat_ind:
        sam_i,y,x = np.where(deformat(X)[...,fi]==1)[:3]
        tokind = coor2tokind([x,y])
        try:
            ww.extend([deformat(attn[i,head,0,ind]) for i,ind in zip(sam_i,tokind)])
        except:
            import ipdb;ipdb.set_trace()
    
    return ww


def plot_example(eyex,eyey,i_range,df_ind,board_inds,s_,a_,model,configs,
                  n_tiles_eye=3,vmin=None,vmax=None,xlim=[0,28],ylim=[32,0],
                  highlight_feat=False,hightligt_layer=None):
    for i in i_range:
        vector_ind = np.where(df_ind==board_inds[i][1])[0][0]
        if vector_ind-n_tiles_eye*25<0:
            continue
        dat1 = s_[i:i+1], a_[i:i+1].long()
        R1 = deformat(generate_attnrollout(model, dat1))
        
        eyes_ = sample_eyes(eyex,eyey,vector_ind,n_tiles_eye,'monkey',tol=0.7)
        if eyes_ is None:
            continue
        plot_game_state(dat1)
        plot_overlayed_attn_eye(dat1, R1,configs, xlim=xlim,ylim=ylim,vmin=vmin,vmax=vmax,eyes=eyes_)
        
        
def plot_game_state(dat1, xlim=[0,28],ylim=[32,0],hold_on=False):
        
    render_2frame_seq(deformat(dat1[0][0]),hold_on=True,markersize=28/(xlim[1]-xlim[0]),tilecolor=[.53,.7,.75],wallcolor=[.2,.2,.3],linecolor=[.5,.42,.05])
    if xlim is not None:
        plt.xlim(xlim)
    if ylim is not None:
        plt.ylim(ylim)
    if not hold_on:
        plt.show()
    
def plot_overlayed_attn_eye(dat1,R1,configs, xlim=[0,28],ylim=[32,0],vmin=None,vmax=None,eyes=None, mark_top5=False,
                            clr = ['#a95056','#50809c','#69bd84','#eaa564','#dfc571'], hold_on=True):
    attn = attn_reshape(R1, configs)[2:34,:]
    tmp = deformat(dat1[0][0]).copy()
    tmp[...,1:17] *= attn[:,:,np.newaxis]
    tmp[...,18:] *= attn[:,:,np.newaxis]
    f,ax = render_2frame_seq(tmp,continuous=True,hold_on=True,tilecolor=[.5,.7,.75],wallcolor=[.2,.2,.3])
    
    alpha_colormap = LinearSegmentedColormap.from_list(
    name='custom_alpha_cmap',
    colors=[(0, 0, 0, 1-alpha*0.1) for alpha in range(0,11)],
    N=attn.size)
    
    if vmax is None:
        vmax = attn.max()
    if vmin is None:
        vmin = attn.min()
    sns.heatmap(attn, cmap=alpha_colormap, cbar=False,vmin=vmin, vmax=vmax)
    if eyes is not None:
        plt.scatter(eyes[:,0]+0.5,eyes[:,1]-2+0.5,color=[0.99,0.35,0.1],alpha=0.35,s=120, zorder=10)
    if xlim is not None:
        plt.xlim(xlim)
    if ylim is not None:
        plt.ylim(ylim)
        
    if mark_top5:
        i_patches = np.flip(np.argsort(R1))[:5]
        xc = (i_patches%14)*2+1
        yc = (i_patches//14)*2+1
        for i in range(5):
            rect = Rectangle(
                (xc[i] - 1, yc[i] - 1),
                2, 2,
                fill=False,
                edgecolor=clr[i],
                linewidth=2, alpha=1-i*0.12)
            ax.add_patch(rect)
    if hold_on==False:
        plt.show()     




class attnmodel(nn.Module):
    def __init__(self):
        super().__init__()
        self.r = nn.Parameter(torch.Tensor([1]).to('cuda'))
        self.r0 = nn.Parameter(torch.Tensor([1]).to('cuda'))
        self.lossfun = nn.MSELoss()

    def forward(self,x,y,n,weight_decay='power'):
        if weight_decay=='power':
            ypred = x[:,0:1]*self.r**n*self.r0 + x[:,1:2]
        elif weight_decay=='linear':
            ypred = x[:,0:1]*(self.r0-self.r*n) + x[:,1:2]
        loss = self.lossfun(ypred,y)
        return ypred,loss
    

class alter_attnmodel(nn.Module):
    def __init__(self,model=1):
        super().__init__()
        self.model=model
        if model==1:
            self.r = nn.Parameter(torch.Tensor([1]).to('cuda'))
            self.r0 = nn.Parameter(torch.Tensor([1]).to('cuda'))
        if model==2:
            self.r = nn.Parameter(torch.Tensor([1]).to('cuda'))
            self.r0 = nn.Parameter(torch.Tensor([1]).to('cuda'))
        if model==3:
            self.r = nn.Parameter(torch.zeros(10).to('cuda'))
        if model==4:
            self.r0 = nn.Parameter(torch.Tensor([1]).to('cuda'))
        if model==5:
            self.r = nn.Parameter(torch.rand(30).to('cuda'))
        if model==6:
            self.r0 = nn.Parameter(torch.Tensor([1]).to('cuda'))
        if model==7:
            self.rs = nn.Parameter(torch.rand(30).to('cuda'))
    
        self.lossfun = nn.MSELoss()

    def forward(self,X,y,n):
        if self.model==1:
            x = torch.stack((X[:,:,:-1].sum(1).sum(1),X[:,:,-1].mean(1)),dim=1)
            ypred = x[:,0:1]*self.r**n*self.r0 + x[:,1:2]
        elif self.model==2:
            x = torch.stack((X[:,:,:-1].sum(1).sum(1),X[:,:,-1].mean(1)),dim=1)
            ypred = x[:,0:1]*(self.r0-self.r*n) + x[:,1:2]
        elif self.model==3:
            x = torch.stack((X[:,:,:-1].sum(1).sum(1),X[:,:,-1].mean(1)),dim=1)
            ypred = x[:,0:1]*(self.r[n.int()]) + x[:,1:2]
        elif self.model==4:
            tile_object_terms = X[:, :, :-1]
            tile_active = tile_object_terms != 0
            tile_has_active = tile_active.any(dim=2)
            tilewise_max = tile_object_terms.masked_fill(~tile_active, -torch.inf).max(2)[0]
            # An object-free tile contributes zero to the patch-level maximum-object term.
            tilewise_max = torch.where(tile_has_active, tilewise_max, torch.zeros_like(tilewise_max)).sum(1)
            x = torch.stack((tilewise_max, X[:, :, -1].mean(1)), dim=1)
            ypred = x[:,0:1]*(self.r0) + x[:,1:2]            
        elif self.model==5:
            x = torch.concat((X[:,:,:-1].sum(1),X[:,:,-1].mean(1,keepdims=True)),dim=1)
            ypred = (x[:,:-1]*self.r).sum(1,keepdims=True) + x[:,-1:]
        elif self.model==6:
            x = torch.stack((X[:,:,:-1].sum(1).sum(1),X[:,:,-1].mean(1)),dim=1)
            ypred = x[:,:1]*self.r0 + x[:,1:2]
        elif self.model==7:
            x = torch.concat((X[:,:,:-1].sum(1),X[:,:,-1].mean(1,keepdims=True)),dim=1)
            object_terms = x[:, :-1]
            active = object_terms != 0
            logits = self.rs.unsqueeze(0).expand_as(object_terms).masked_fill(~active, -torch.inf)
            has_active = active.any(dim=1, keepdim=True)
            # An object-free patch has no object term and retains only its baseline.
            logits = torch.where(has_active, logits, torch.zeros_like(logits))
            weights = logits.softmax(-1)
            ypred = (object_terms * weights).sum(1, keepdims=True) + x[:, -1:]

            
        loss = self.lossfun(ypred,y)
        return ypred,loss
    
def _load_objattn_cache(datapath, monkey, dataset):
    with open(os.path.join(datapath, f'objattn_{monkey}_{dataset}.pkl'), 'rb') as f:
        return pickle.load(f)


def _alternative_head_arrays(payload, selind, head):
    s_gen, p_attn_ori, p_attn_samples, o_attn_samples, i_patch, n_obj, n_overlap = payload
    lengths = np.array([x.shape[0] for x in o_attn_samples], dtype=np.int64)
    splits = np.concatenate(([0], np.cumsum(lengths)))
    x = np.concatenate(o_attn_samples, axis=0)[:, head, :, :][:, :, selind].astype(np.float32, copy=False)
    tile_feature = x[:, :, :-1].astype(np.float64, copy=False)
    feature_sum = tile_feature.sum(axis=1)
    pac_mean = x[:, :, -1].mean(axis=1).astype(np.float64, copy=False)
    y = np.concatenate(p_attn_samples, axis=0)[:, head].astype(np.float64, copy=False)
    y_ori = np.concatenate(p_attn_ori, axis=0)[:, head].astype(np.float64, copy=False)
    n_overlap_all = np.concatenate(n_overlap).astype(np.int64, copy=False)
    tile_active = tile_feature != 0
    tile_has_active = tile_active.any(axis=2)
    tilewise_max = np.where(tile_active, tile_feature, -np.inf).max(axis=2)
    # An object-free tile contributes zero to the patch-level maximum-object term.
    tilewise_max[~tile_has_active] = 0.0
    return {
        'feature_sum': feature_sum,
        'sum_nonpac': feature_sum.sum(axis=1),
        'max_nonpac': tilewise_max.sum(axis=1),
        'pac_mean': pac_mean,
        'y': y,
        'y_ori': y_ori,
        'n': n_overlap_all,
        'splits': splits,
    }


def _scalar_lstsq(x, y):
    denom = np.dot(x, x)
    if denom == 0:
        raise ValueError('Cannot fit scalar coefficient because the design vector has zero norm')
    return np.array([np.dot(x, y) / denom])


def _fit_power_decay(sum_nonpac, pac_mean, n_overlap_all, y):
    target = y - pac_mean

    def objective(params):
        r, r0 = params
        rn = r ** n_overlap_all
        pred = sum_nonpac * rn * r0
        err = pred - target
        loss = np.mean(err ** 2)

        drn = np.zeros_like(n_overlap_all, dtype=np.float64)
        nonzero_n = n_overlap_all != 0
        drn[nonzero_n] = n_overlap_all[nonzero_n] * (r ** (n_overlap_all[nonzero_n] - 1))
        grad_r = 2 * np.mean(err * sum_nonpac * r0 * drn)
        grad_r0 = 2 * np.mean(err * sum_nonpac * rn)
        return loss, np.array([grad_r, grad_r0])

    result = minimize(lambda p: objective(p)[0], np.array([1.0, 1.0]), jac=lambda p: objective(p)[1], method='BFGS')
    if not result.success:
        raise RuntimeError(f'Power-decay alternative model fit failed: {result.message}')
    return [np.array([result.x[0]]), np.array([result.x[1]])]


def _fit_alternative_params(model, data, device='cuda', model7_max_iter=120):
    feature_sum = data['feature_sum']
    sum_nonpac = data['sum_nonpac']
    max_nonpac = data['max_nonpac']
    pac_mean = data['pac_mean']
    y = data['y']
    n = data['n']
    target_pac = y - pac_mean

    if model == 1:
        return _fit_power_decay(sum_nonpac, pac_mean, n, y)
    if model == 2:
        design = np.column_stack((-sum_nonpac * n, sum_nonpac))
        beta, _, _, _ = np.linalg.lstsq(design, target_pac, rcond=None)
        return [np.array([beta[0]]), np.array([beta[1]])]
    if model == 3:
        r = np.zeros(10, dtype=np.float64)
        for i_n in np.unique(n):
            idx = n == i_n
            r[int(i_n)] = _scalar_lstsq(sum_nonpac[idx], target_pac[idx])[0]
        return [r]
    if model == 4:
        return [_scalar_lstsq(max_nonpac, target_pac)]
    if model == 5:
        beta, _, _, _ = np.linalg.lstsq(feature_sum, target_pac, rcond=None)
        return [beta]
    if model == 6:
        return [_scalar_lstsq(sum_nonpac, target_pac)]
    if model == 7:
        x_t = torch.as_tensor(feature_sum, dtype=torch.float32, device=device)
        y_t = torch.as_tensor(y, dtype=torch.float32, device=device).view(-1, 1)
        active_t = x_t != 0
        has_active_t = active_t.any(dim=1, keepdim=True)
        rs = torch.zeros(feature_sum.shape[1], dtype=torch.float32, device=device, requires_grad=True)
        optimizer = optim.LBFGS([rs], lr=1.0, max_iter=model7_max_iter, line_search_fn='strong_wolfe')

        def closure():
            optimizer.zero_grad()
            logits = rs.unsqueeze(0).expand_as(x_t).masked_fill(~active_t, -torch.inf)
            # An object-free patch has no object term and retains only its baseline.
            logits = torch.where(has_active_t, logits, torch.zeros_like(logits))
            weights = logits.softmax(-1)
            pred = (x_t * weights).sum(1, keepdim=True) + torch.as_tensor(
                pac_mean, dtype=torch.float32, device=device
            ).view(-1, 1)
            loss = F.mse_loss(pred, y_t)
            loss.backward()
            return loss

        optimizer.step(closure)
        return [deformat(rs)]
    raise ValueError(f'Unknown alternative model id: {model}')


def _predict_alternative_model(model, params, data):
    feature_sum = data['feature_sum']
    sum_nonpac = data['sum_nonpac']
    max_nonpac = data['max_nonpac']
    pac_mean = data['pac_mean']
    n = data['n']

    if model == 1:
        return sum_nonpac * (params[0][0] ** n) * params[1][0] + pac_mean
    if model == 2:
        return sum_nonpac * (params[1][0] - params[0][0] * n) + pac_mean
    if model == 3:
        return sum_nonpac * params[0][n] + pac_mean
    if model == 4:
        return max_nonpac * params[0][0] + pac_mean
    if model == 5:
        return feature_sum @ params[0] + pac_mean
    if model == 6:
        return sum_nonpac * params[0][0] + pac_mean
    if model == 7:
        active = feature_sum != 0
        has_active = active.any(axis=1, keepdims=True)
        logits = np.broadcast_to(np.asarray(params[0]), feature_sum.shape).copy()
        logits[~active] = -np.inf
        # An object-free patch has no object term and retains only its baseline.
        logits[~has_active[:, 0], :] = 0.0
        weights = softmax(logits, axis=-1)
        return (feature_sum * weights).sum(axis=1) + pac_mean
    raise ValueError(f'Unknown alternative model id: {model}')


def _alternative_correlations(model, params, test_data):
    y_pred = _predict_alternative_model(model, params, test_data)
    rcc = []
    rcco = []
    for start, end in zip(test_data['splits'][:-1], test_data['splits'][1:]):
        rcc.append(stats.spearmanr(y_pred[start:end], test_data['y'][start:end]).statistic)
        rcco.append(stats.spearmanr(y_pred[start:end], test_data['y_ori'][start:end]).statistic)
    return np.array(rcc), np.array(rcco)


def multilinear_model_fitting_altermodels(selind, model=0, monkey='omega', datapath='',
                                          train_payload=None, test_payload=None, device='cuda'):
    if train_payload is None:
        train_payload = _load_objattn_cache(datapath, monkey, 'train')
    if test_payload is None:
        test_payload = _load_objattn_cache(datapath, monkey, 'test')

    model_paras = []
    rcc = []
    rcco = []
    for head in range(2):
        train_data = _alternative_head_arrays(train_payload, selind, head)
        test_data = _alternative_head_arrays(test_payload, selind, head)
        params = _fit_alternative_params(model, train_data, device=device)
        recon_corr_ne, recon_corr_ori_ne = _alternative_correlations(model, params, test_data)
        model_paras.append(params)
        rcc.append(recon_corr_ne)
        rcco.append(recon_corr_ori_ne)
    return model_paras, rcc, rcco


# =============================================================================
# Refactored full-run helpers for main_new.py
# =============================================================================
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import time

@dataclass
class SessionLookup:
    board_by_prefix: Dict[str, int]
    eye_by_prefix: Dict[str, int]
    js_by_prefix: Dict[str, int]

@dataclass
class SessionBundle:
    prefix: str
    board_index: int
    eye_file: Optional[str]
    js_file: Optional[str]
    game_info: object
    action: object
    inds: object
    observation: object
    s_cpu: object
    action_n: object
    s_gpu: torch.Tensor
    action_gpu: torch.Tensor
    eyes: Optional[np.ndarray] = None
    df_ind: Optional[np.ndarray] = None
    joystick: Optional[object] = None

@dataclass
class AttentionCache:
    rollout: np.ndarray
    layer_head_attn: np.ndarray
    rollout_terms: np.ndarray
    rollout_by_layer: np.ndarray
    raw_head_attn: np.ndarray
    forward_count: int
    elapsed_sec: float


def _session_prefix(filename: str, n: int = 18) -> str:
    return filename[:n]


def build_session_lookup(fns_board: Sequence[str], fns_eye: Sequence[str], fns_js: Sequence[str], prefix_len: int = 18) -> SessionLookup:
    def build(files: Sequence[str], label: str) -> Dict[str, int]:
        out = {}
        duplicates = []
        for i, fn in enumerate(files):
            prefix = _session_prefix(fn, prefix_len)
            if prefix in out:
                duplicates.append(prefix)
                continue
            out[prefix] = i
        if duplicates:
            preview = ', '.join(sorted(set(duplicates))[:10])
            if label == 'board':
                print(f'Duplicate board session prefixes found; using first os.listdir match: {preview}')
            else:
                raise ValueError(f'Duplicate {label} session prefixes: {preview}')
        return out
    return SessionLookup(
        board_by_prefix=build(fns_board, 'board'),
        eye_by_prefix=build(fns_eye, 'eye'),
        js_by_prefix=build(fns_js, 'joystick'),
    )


def load_session_bundle(
    board_index: int,
    fns_board: Sequence[str],
    fns_eye: Sequence[str],
    fns_js: Sequence[str],
    lookup: SessionLookup,
    gamedata_path: str,
    eyedata_path: Optional[str] = None,
    jsdata_path: Optional[str] = None,
    device: str = 'cuda',
) -> SessionBundle:
    board_file = fns_board[board_index]
    prefix = _session_prefix(board_file)
    game_info, action, inds, observation, s_cpu, action_n, s_gpu, action_gpu = prepare_data(
        board_index, '', gamedata_path, device=device
    )

    eye_file = None
    eyes = None
    df_ind = None
    eye_index = lookup.eye_by_prefix.get(prefix)
    if eyedata_path is not None and eye_index is not None:
        eye_file = fns_eye[eye_index]
        with open(os.path.join(eyedata_path, eye_file), 'rb') as f:
            eyes, df_ind = pickle.load(f)
    elif eyedata_path is not None:
        raise FileNotFoundError(f'No eye-data file matched board session prefix: {prefix}')

    js_file = None
    joystick = None
    js_index = lookup.js_by_prefix.get(prefix)
    if jsdata_path is not None and js_index is not None:
        js_file = fns_js[js_index]
        with open(os.path.join(jsdata_path, js_file), 'rb') as f:
            [joystick] = pickle.load(f)
    elif jsdata_path is not None:
        raise FileNotFoundError(f'No joystick-data file matched board session prefix: {prefix}')

    return SessionBundle(
        prefix=prefix,
        board_index=board_index,
        eye_file=eye_file,
        js_file=js_file,
        game_info=game_info,
        action=action,
        inds=inds,
        observation=observation,
        s_cpu=s_cpu,
        action_n=action_n,
        s_gpu=s_gpu,
        action_gpu=action_gpu,
        eyes=eyes,
        df_ind=df_ind,
        joystick=joystick,
    )


def _batch_ranges(n: int, batch_size: int):
    for start in range(0, n, batch_size):
        yield start, min(start + batch_size, n)


def batch_ranges(n: int, batch_size: int):
    return _batch_ranges(n, batch_size)


def compute_attention_cache(model, s_gpu: torch.Tensor, action_gpu: torch.Tensor, batch_size: int = 128, softmax: bool = True) -> AttentionCache:
    was_training = model.training
    model.eval()
    rollout_batches = []
    layer_head_batches = []
    terms_batches = []
    rollout_layer_batches = []
    raw_head_batches = []
    forward_count = 0
    t0 = time.perf_counter()
    try:
        with torch.inference_mode():
            for start, end in tqdm(list(_batch_ranges(s_gpu.shape[0], batch_size))):
                dat1 = s_gpu[start:end, ...], action_gpu[start:end].long()
                _, _ = model(dat1, register_hook=True)
                A = []
                for blk in model.encode:
                    cam = blk.attn.get_attention_map() if softmax else blk.attn.get_unnormed_attn_map()
                    A.append(deformat(cam))
                if len(A) != 2:
                    raise ValueError(f'compute_attention_cache currently expects 2 layers, got {len(A)}')
                A_tilde = [np.mean(x, axis=1) * 0.5 + np.repeat(np.eye(x.shape[-1])[np.newaxis, :, :] * 0.5, x.shape[0], axis=0) for x in A]
                A_tilde_rev = list(reversed(A_tilde))
                rollout = np.array([reduce(np.dot, [x[i, :, :] for x in A_tilde_rev])[0, 1:] for i in range(A_tilde_rev[0].shape[0])])
                layer_head = einops.rearrange(
                    np.array([[A[0][:, k, 0, 1:] for k in range(A[0].shape[1])],
                              [A[1][:, k, 0, 1:] for k in range(A[1].shape[1])]]),
                    'l h n d -> n (l h) d'
                )
                terms = []
                raw_head = []
                for i in range(A[0].shape[0]):
                    term = np.array([
                        np.linalg.norm(A[1][i, :, 0, :].mean(0) @ A[0][i, :, :, 1:].mean(0)),
                        np.linalg.norm(A[0][i, :, 0, 1:].mean(0)),
                        np.linalg.norm(A[1][i, :, 0, 1:].mean(0)),
                    ])
                    terms.append(term / term.sum())
                    raw_head.append([A[0][i, 0, 0, 1:], A[0][i, 1, 0, 1:], A[1][i, 0, 0, 1:], A[1][i, 1, 0, 1:]])
                rollout_batches.append(rollout)
                layer_head_batches.append(layer_head)
                terms_batches.append(np.array(terms))
                rollout_layer_batches.append(rollout)
                raw_head_batches.append(np.array(raw_head))
                forward_count += 1
    finally:
        if was_training:
            model.train()
    return AttentionCache(
        rollout=np.concatenate(rollout_batches, axis=0),
        layer_head_attn=np.concatenate(layer_head_batches, axis=0),
        rollout_terms=np.concatenate(terms_batches, axis=0),
        rollout_by_layer=np.concatenate(rollout_layer_batches, axis=0),
        raw_head_attn=np.concatenate(raw_head_batches, axis=0),
        forward_count=forward_count,
        elapsed_sec=time.perf_counter() - t0,
    )


def _df_index_lookup(df_index: np.ndarray) -> Dict[object, int]:
    return {v: i for i, v in enumerate(df_index)}


def _valid_eye_sample_indices(inds, df_index, n_tiles_eye: int, sub: str):
    df_lookup = None if sub == 'human' else _df_index_lookup(df_index)
    for i in range(len(inds)):
        if sub == 'human':
            vector_ind = inds[i][0]
            if vector_ind - n_tiles_eye < 0:
                continue
        else:
            key = inds[i][1]
            if key not in df_lookup:
                continue
            vector_ind = df_lookup[key]
            if vector_ind - n_tiles_eye * 25 < 0:
                continue
        yield i, vector_ind


def compute_eye_metrics_from_scores(
    eyex,
    eyey,
    s_,
    a_,
    inds,
    scores: np.ndarray,
    configs,
    wall,
    n_tiles_eye: int = 3,
    sub: str = 'monkey',
    df_index=None,
    nonempty_only: bool = False,
    shuffle: bool = False,
):
    d = []
    for i, vector_ind in tqdm(list(_valid_eye_sample_indices(inds, df_index, n_tiles_eye, sub))):
        eyes_ = sample_eyes(eyex, eyey, vector_ind + 25, n_tiles_eye, sub)
        if eyes_ is None:
            continue
        R = scores[i]
        if nonempty_only:
            objsum = s_[i, ..., 1:17].sum(-1) + s_[i, ..., 18:].sum(-1)
            nonempty_tok = np.unique(coor2tokind(np.flipud(np.stack(np.where(deformat(objsum > 0))))))
            R_local = R[nonempty_tok - 1]
            tok_ind = nonempty_tok[R_local.argsort()] - 1
            if shuffle:
                np.random.shuffle(tok_ind)
            d.append(all_patches_distance_kernal([], eyes_, tok_ind=tok_ind))
        else:
            d.append(all_patches_distance_kernal(R, eyes_))
    return d


def compute_heatmap_correlation_from_scores(
    eyex,
    eyey,
    s_,
    inds,
    scores: np.ndarray,
    n_tiles_eye: int = 3,
    sub: str = 'monkey',
    df_index=None,
    kernel_size=None,
    corr_ker: int = 4,
    control: bool = True,
):
    corr = []
    shuf_corr = []
    shuf_obj_corr = []
    for i, vector_ind in tqdm(list(_valid_eye_sample_indices(inds, df_index, n_tiles_eye, sub))):
        R = scores[i]
        R_heat = R.reshape(16, 14)
        eyes_ = sample_eyes(eyex, eyey, vector_ind + 25, n_tiles_eye, sub)
        if eyes_ is None:
            continue
        eyes_ = eyes_ / 2
        eyes_[:, 1] = eyes_[:, 1] - 1
        eye_heat = np.histogram2d(eyes_[:, 0], eyes_[:, 1], bins=(np.arange(15) - 0.5, np.arange(17) - 0.5))[0] / len(eyes_)
        eye_heat = eye_heat.T
        q = ndimage.gaussian_filter(R_heat, sigma=kernel_size) if kernel_size is not None else R_heat
        matrix1 = eye_heat
        matrix2 = q
        norm_factor = np.sqrt(np.sum(matrix1 ** 2) * np.sum(matrix2 ** 2))
        if norm_factor == 0:
            norm_factor += 1e-9
        cross_correlation = (signal.correlate2d(matrix1, matrix2, boundary='fill', mode='same', fillvalue=0) / norm_factor)[7-corr_ker:7+corr_ker+1, 6-corr_ker:6+corr_ker+1]
        corr.append(cross_correlation.max())
        if control:
            R_shuf = R.copy()
            np.random.shuffle(R_shuf)
            q = ndimage.gaussian_filter(R_shuf.reshape(16, 14), sigma=kernel_size) if kernel_size is not None else R_shuf.reshape(16, 14)
            norm_factor = np.sqrt(np.sum(matrix1 ** 2) * np.sum(q ** 2))
            if norm_factor == 0:
                norm_factor += 1e-9
            cross_correlation = (signal.correlate2d(matrix1, q, boundary='fill', mode='same', fillvalue=0) / norm_factor)[7-corr_ker:7+corr_ker+1, 6-corr_ker:6+corr_ker+1]
            shuf_corr.append(cross_correlation.max())
            obj_tiles = deformat((s_[i][..., 1:17] + s_[i][..., 18:]).sum(-1)).squeeze()
            y, x = np.where(obj_tiles > 0)
            tokind = np.unique(coor2tokind([x, y])) - 1
            tokind_shuf = tokind.copy()
            np.random.shuffle(tokind_shuf)
            R_obj_shuf = R.copy()
            R_obj_shuf[tokind] = R_obj_shuf[tokind_shuf]
            q = ndimage.gaussian_filter(R_obj_shuf.reshape(16, 14), sigma=kernel_size) if kernel_size is not None else R_obj_shuf.reshape(16, 14)
            norm_factor = np.sqrt(np.sum(matrix1 ** 2) * np.sum(q ** 2))
            if norm_factor == 0:
                norm_factor += 1e-9
            cross_correlation = (signal.correlate2d(matrix1, q, boundary='fill', mode='same', fillvalue=0) / norm_factor)[7-corr_ker:7+corr_ker+1, 6-corr_ker:6+corr_ker+1]
            shuf_obj_corr.append(cross_correlation.max())
    if control:
        return corr, shuf_corr, shuf_obj_corr
    return corr


def compute_nonempty_dist_and_heatmap_from_scores(
    eyex,
    eyey,
    s_,
    inds,
    scores: np.ndarray,
    configs,
    wall,
    n_tiles_eye: int = 3,
    sub: str = 'monkey',
    df_index=None,
    kernel_size=None,
    corr_ker: int = 4,
    control: bool = True,
):
    inputs = prepare_eye_metric_inputs(
        eyex, eyey, s_, inds, df_index, sub=sub,
        metric_tiles=n_tiles_eye, sac_tiles=n_tiles_eye, include_sac=False
    )
    dist_nonempty = []
    corr = []
    shuf_corr = []
    shuf_obj_corr = []
    for record in inputs.metric_records:
        R = scores[record.sample_index]
        if not np.all(np.isfinite(R)):
            continue
        if record.nonempty_tok0.size == 0:
            dist_nonempty.append(np.array([]))
        else:
            R_local = R[record.nonempty_tok0]
            tok_ind = record.nonempty_tok0[np.argsort(R_local)]
            dist_nonempty.append(_patch_distance_ordered(tok_ind, record.eyes))

        corr.append(_peak_cross_correlation(record.eye_heat, R.reshape(16, 14), kernel_size, corr_ker))
        if control:
            R_shuf = R.copy()
            np.random.shuffle(R_shuf)
            shuf_corr.append(_peak_cross_correlation(record.eye_heat, R_shuf.reshape(16, 14), kernel_size, corr_ker))
            R_obj_shuf = R.copy()
            if record.obj_tok0.size > 0:
                tokind_shuf = record.obj_tok0.copy()
                np.random.shuffle(tokind_shuf)
                R_obj_shuf[record.obj_tok0] = R_obj_shuf[tokind_shuf]
            shuf_obj_corr.append(_peak_cross_correlation(record.eye_heat, R_obj_shuf.reshape(16, 14), kernel_size, corr_ker))

    if control:
        return dist_nonempty, (corr, shuf_corr, shuf_obj_corr)
    return dist_nonempty, corr


def compute_sac_time_distribution_from_scores(
    eyex,
    eyey,
    inds,
    scores: np.ndarray,
    n_tiles_eye: int = 15,
    sub: str = 'monkey',
    df_index=None,
):
    d = [[] for _ in range(5)]
    for i, vector_ind in tqdm(list(_valid_eye_sample_indices(inds, df_index, n_tiles_eye, sub))):
        eyes_ = sample_eyes(eyex, eyey, vector_ind + 25, n_tiles_eye, sub, keeplen=True)
        if eyes_ is None:
            continue
        R = scores[i]
        tiles = [tokind2coor(R.argsort()[-rank] + 1) for rank in np.arange(1, 6)]
        for j, ts in enumerate(tiles):
            d[j].append(np.min([np.sqrt((t - eyes_) ** 2).sum(1) for t in np.array(ts)], axis=0))
    return np.array([np.array(x) for x in d])


PATCH_TILE_XY = np.array(
    [[(x * 2, y * 2 + 2), (x * 2 + 1, y * 2 + 2), (x * 2, y * 2 + 3), (x * 2 + 1, y * 2 + 3)]
     for y in range(16) for x in range(14)],
    dtype=np.float32,
)


@dataclass
class EyeMetricRecord:
    sample_index: int
    eyes: np.ndarray
    eye_heat: np.ndarray
    nonempty_tok0: np.ndarray
    obj_tok0: np.ndarray


@dataclass
class SacTimeRecord:
    sample_index: int
    eyes: np.ndarray


@dataclass
class EyeMetricInputs:
    metric_records: List[EyeMetricRecord]
    sac_records: List[SacTimeRecord]


def _sample_eyes_from_xy(eyes_xy, vector_ind, n_tiles_eye, mode, offset=0, tol=1 / 5, keeplen=False):
    if mode == 'human':
        eyes_ = eyes_xy[vector_ind - n_tiles_eye + offset:vector_ind + offset].copy()
    else:
        eyes_ = eyes_xy[vector_ind - 25 * n_tiles_eye + offset:vector_ind + offset].copy()
    del_i = (eyes_[:, 0] < -1) | (eyes_[:, 0] > 28) | (eyes_[:, 1] < -1) | (eyes_[:, 1] > 36)
    if np.sum(del_i) / len(eyes_) > tol:
        return None
    if keeplen:
        eyes_[del_i, :] = np.nan
        return eyes_
    return np.delete(eyes_, del_i, axis=0)


def _patch_distance_ordered(tok_ind0, eyes_):
    coords = PATCH_TILE_XY[np.asarray(tok_ind0, dtype=np.int64)]
    dist = np.sqrt(((coords[:, :, None, :] - eyes_[None, None, :, :]) ** 2).sum(-1))
    return dist.min(axis=1).mean(axis=1)


def _score_distance_vectorized(R, eyes_, tok_ind=None):
    if tok_ind is None:
        tok_ind = np.argsort(R)
    return _patch_distance_ordered(tok_ind, eyes_)


def _nonempty_tokens0(s_i):
    objsum = s_i[..., 1:17].sum(-1) + s_i[..., 18:].sum(-1)
    y, x = np.where(objsum > 0)
    if len(x) == 0:
        return np.array([], dtype=np.int64)
    return np.unique(coor2tokind(np.flipud(np.stack((y, x))))).astype(np.int64) - 1


def _object_tokens0(s_i):
    obj_tiles = (s_i[..., 1:17] + s_i[..., 18:]).sum(-1).squeeze()
    y, x = np.where(obj_tiles > 0)
    if len(x) == 0:
        return np.array([], dtype=np.int64)
    return np.unique(coor2tokind([x, y])).astype(np.int64) - 1


def _eye_heat_from_window(eyes_):
    eyes_h = eyes_ / 2
    eyes_h[:, 1] = eyes_h[:, 1] - 1
    return (np.histogram2d(
        eyes_h[:, 0],
        eyes_h[:, 1],
        bins=(np.arange(15) - 0.5, np.arange(17) - 0.5),
    )[0] / len(eyes_h)).T


def prepare_eye_metric_inputs(eyex, eyey, s_, inds, df_index, sub='monkey', metric_tiles=3, sac_tiles=15, include_sac=True):
    eyes_xy = np.column_stack((eyex, eyey))
    s_np = deformat(s_)
    metric_records = []
    for i, vector_ind in _valid_eye_sample_indices(inds, df_index, metric_tiles, sub):
        eyes_ = _sample_eyes_from_xy(eyes_xy, vector_ind + 25, metric_tiles, sub)
        if eyes_ is None:
            continue
        metric_records.append(EyeMetricRecord(
            sample_index=i,
            eyes=eyes_,
            eye_heat=_eye_heat_from_window(eyes_.copy()),
            nonempty_tok0=_nonempty_tokens0(s_np[i]),
            obj_tok0=_object_tokens0(s_np[i]),
        ))

    sac_records = []
    if include_sac:
        for i, vector_ind in _valid_eye_sample_indices(inds, df_index, sac_tiles, sub):
            eyes_ = _sample_eyes_from_xy(eyes_xy, vector_ind + 25, sac_tiles, sub, keeplen=True)
            if eyes_ is None:
                continue
            sac_records.append(SacTimeRecord(sample_index=i, eyes=eyes_))
    return EyeMetricInputs(metric_records=metric_records, sac_records=sac_records)


def _peak_cross_correlation(eye_heat, score_heat, kernel_size, corr_ker):
    q = ndimage.gaussian_filter(score_heat, sigma=kernel_size) if kernel_size is not None else score_heat
    norm_factor = np.sqrt(np.sum(eye_heat ** 2) * np.sum(q ** 2))
    if norm_factor == 0:
        norm_factor += 1e-9
    cross_correlation = (signal.correlate2d(
        eye_heat, q, boundary='fill', mode='same', fillvalue=0
    ) / norm_factor)[7 - corr_ker:7 + corr_ker + 1, 6 - corr_ker:6 + corr_ker + 1]
    return cross_correlation.max()


def _top5_sac_distances(R, eyes_):
    top5 = np.argpartition(R, -5)[-5:]
    top5 = top5[np.argsort(R[top5])[::-1]]
    out = []
    for tok in top5:
        coords = PATCH_TILE_XY[tok]
        # dist = np.abs(coords[:, None, :] - eyes_[None, :, :]).sum(-1) # manhattan dist
        dist = np.sqrt(((coords[:, None, :] - eyes_[None, :, :]) ** 2).sum(-1)) # euclidean dist
        out.append(dist.min(axis=0))
    return out


def _finite_score_records(records, scores, shuffled_scores=None):
    valid = []
    for record in records:
        score = scores[record.sample_index]
        if not np.all(np.isfinite(score)):
            continue
        if shuffled_scores is not None:
            shuffled_score = shuffled_scores[record.sample_index]
            if not np.all(np.isfinite(shuffled_score)):
                continue
        valid.append(record)
    return valid


def compute_session_eye_metrics(scores, inputs: EyeMetricInputs, shuffled_scores=None,
                                kernel_size=None, corr_ker=4, n_workers=1):
    if shuffled_scores is None:
        shuffled_scores = scores
    metric_records = _finite_score_records(inputs.metric_records, scores, shuffled_scores)
    sac_records = _finite_score_records(inputs.sac_records, scores)

    def metric_one(record):
        rng = np.random.default_rng()
        i = record.sample_index
        R = scores[i]
        R_shuffled_position = shuffled_scores[i]
        d_roll = _score_distance_vectorized(R, record.eyes)
        d_shuf = _score_distance_vectorized(R_shuffled_position, record.eyes)

        if record.nonempty_tok0.size == 0:
            d_nonempty = np.array([])
            d_shuf_nonempty = np.array([])
        else:
            R_local = R[record.nonempty_tok0]
            tok_ind = record.nonempty_tok0[np.argsort(R_local)]
            d_nonempty = _patch_distance_ordered(tok_ind, record.eyes)
            tok_ind_shuf = tok_ind.copy()
            rng.shuffle(tok_ind_shuf)
            d_shuf_nonempty = _patch_distance_ordered(tok_ind_shuf, record.eyes)

        corr = _peak_cross_correlation(record.eye_heat, R.reshape(16, 14), kernel_size, corr_ker)
        R_full_shuf = R.copy()
        rng.shuffle(R_full_shuf)
        shuf_corr = _peak_cross_correlation(record.eye_heat, R_full_shuf.reshape(16, 14), kernel_size, corr_ker)

        R_obj_shuf = R.copy()
        if record.obj_tok0.size > 0:
            tokind_shuf = record.obj_tok0.copy()
            rng.shuffle(tokind_shuf)
            R_obj_shuf[record.obj_tok0] = R_obj_shuf[tokind_shuf]
        shuf_obj_corr = _peak_cross_correlation(record.eye_heat, R_obj_shuf.reshape(16, 14), kernel_size, corr_ker)
        return d_roll, d_shuf, d_nonempty, d_shuf_nonempty, corr, shuf_corr, shuf_obj_corr

    def sac_one(record):
        return _top5_sac_distances(scores[record.sample_index], record.eyes)

    if n_workers is None or n_workers <= 1:
        metric_results = [metric_one(record) for record in tqdm(metric_records)]
        sac_results = [sac_one(record) for record in tqdm(sac_records)]
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=int(n_workers)) as executor:
            metric_results = list(tqdm(executor.map(metric_one, metric_records), total=len(metric_records)))
            sac_results = list(tqdm(executor.map(sac_one, sac_records), total=len(sac_records)))

    d_top5 = [[] for _ in range(5)]
    for result in sac_results:
        for j, dist in enumerate(result):
            d_top5[j].append(dist)

    return {
        'd_rollout': [x[0] for x in metric_results],
        'd_shuf': [x[1] for x in metric_results],
        'd_rollout_nonempty': [x[2] for x in metric_results],
        'd_shuf_nonempty': [x[3] for x in metric_results],
        'corr_rollout': ([x[4] for x in metric_results],
                         [x[5] for x in metric_results],
                         [x[6] for x in metric_results]),
        'd_top5_time': np.array([np.array(x) for x in d_top5]),
    }


def compute_session_distance_metrics(scores, inputs: EyeMetricInputs, shuffled_scores=None, n_workers=1):
    if shuffled_scores is None:
        shuffled_scores = scores
    metric_records = _finite_score_records(inputs.metric_records, scores, shuffled_scores)

    def metric_one(record):
        rng = np.random.default_rng()
        i = record.sample_index
        R = scores[i]
        R_shuffled_position = shuffled_scores[i]
        d_nonempty = np.array([])
        d_shuf_nonempty = np.array([])
        if record.nonempty_tok0.size > 0:
            R_local = R[record.nonempty_tok0]
            tok_ind = record.nonempty_tok0[np.argsort(R_local)]
            d_nonempty = _patch_distance_ordered(tok_ind, record.eyes)
            tok_ind_shuf = tok_ind.copy()
            rng.shuffle(tok_ind_shuf)
            d_shuf_nonempty = _patch_distance_ordered(tok_ind_shuf, record.eyes)
        return (
            _score_distance_vectorized(R, record.eyes),
            _score_distance_vectorized(R_shuffled_position, record.eyes),
            d_nonempty,
            d_shuf_nonempty,
        )

    if n_workers is None or n_workers <= 1:
        metric_results = [metric_one(record) for record in metric_records]
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=int(n_workers)) as executor:
            metric_results = list(executor.map(metric_one, metric_records))

    return {
        'd_rollout': [x[0] for x in metric_results],
        'd_shuf': [x[1] for x in metric_results],
        'd_rollout_nonempty': [x[2] for x in metric_results],
        'd_shuf_nonempty': [x[3] for x in metric_results],
    }


def compute_cross_subject_distance_cache(
    model_subject,
    data_subject,
    model,
    fns_board,
    fns_eye,
    fns_js,
    eyedata_path,
    gamedata_path,
    attn_batch_size=128,
    eye_metric_workers=1,
    device='cuda',
):
    lookup = build_session_lookup(fns_board, fns_eye, [])
    d_rollout = []
    d_shuf = []
    d_rollout_nonempty = []
    d_shuf_nonempty = []
    total_forwards = 0
    for ifile, fn in enumerate(fns_eye):
        prefix = fn[:18]
        if prefix not in lookup.board_by_prefix:
            print(f'cross-subject {model_subject}_on_{data_subject}: eye file {ifile} skipped')
            continue
        i_boardfile = lookup.board_by_prefix[prefix]
        print(f'cross-subject {model_subject}_on_{data_subject} session {ifile}: board={i_boardfile}, prefix={prefix}')
        bundle = load_session_bundle(
            i_boardfile, fns_board, fns_eye, fns_js, lookup,
            gamedata_path, eyedata_path=eyedata_path, jsdata_path=None, device=device
        )
        if bundle.eyes is None or bundle.df_ind is None:
            raise ValueError(f'Missing eye data for {data_subject} session {prefix}')
        eyex, eyey = bundle.eyes.T
        cache = compute_attention_cache(
            model, bundle.s_gpu, bundle.action_gpu,
            batch_size=attn_batch_size, softmax=True
        )
        total_forwards += cache.forward_count
        if cache.rollout.shape[0] != bundle.s_gpu.shape[0]:
            raise ValueError(
                f'Cross-subject attention cache shape mismatch for {prefix}: '
                f'{cache.rollout.shape[0]} vs {bundle.s_gpu.shape[0]}'
            )
        shufind = np.random.permutation(cache.rollout.shape[0])
        eye_inputs = prepare_eye_metric_inputs(
            eyex + 0.5, eyey - 1.5, bundle.s_gpu, bundle.inds, bundle.df_ind,
            sub='monkey', metric_tiles=3, sac_tiles=3, include_sac=False
        )
        distance_metrics = compute_session_distance_metrics(
            cache.rollout, eye_inputs, shuffled_scores=cache.rollout[shufind],
            n_workers=eye_metric_workers
        )
        d_rollout.append(distance_metrics['d_rollout'])
        d_shuf.append(distance_metrics['d_shuf'])
        d_rollout_nonempty.append(distance_metrics['d_rollout_nonempty'])
        d_shuf_nonempty.append(distance_metrics['d_shuf_nonempty'])

    return {
        'model_subject': model_subject,
        'data_subject': data_subject,
        'd_rollout': d_rollout,
        'd_shuf': d_shuf,
        'd_rollout_nonempty': d_rollout_nonempty,
        'd_shuf_nonempty': d_shuf_nonempty,
        'forward_count': total_forwards,
        'attn_batch_size': attn_batch_size,
    }


def compute_eye_metrics_from_scores(
    eyex,
    eyey,
    s_,
    a_,
    inds,
    scores: np.ndarray,
    configs,
    wall,
    n_tiles_eye: int = 3,
    sub: str = 'monkey',
    df_index=None,
    nonempty_only: bool = False,
    shuffle: bool = False,
    show_progress: bool = True,
):
    inputs = prepare_eye_metric_inputs(
        eyex, eyey, s_, inds, df_index, sub=sub,
        metric_tiles=n_tiles_eye, sac_tiles=n_tiles_eye, include_sac=False
    )
    out = []
    records = tqdm(inputs.metric_records) if show_progress else inputs.metric_records
    for record in records:
        R = scores[record.sample_index]
        if not np.all(np.isfinite(R)):
            continue
        if nonempty_only:
            if record.nonempty_tok0.size == 0:
                out.append(np.array([]))
                continue
            R_local = R[record.nonempty_tok0]
            tok_ind = record.nonempty_tok0[np.argsort(R_local)]
            if shuffle:
                np.random.shuffle(tok_ind)
            out.append(_patch_distance_ordered(tok_ind, record.eyes))
        else:
            out.append(_score_distance_vectorized(R, record.eyes))
    return out


def compute_heatmap_correlation_from_scores(
    eyex,
    eyey,
    s_,
    inds,
    scores: np.ndarray,
    n_tiles_eye: int = 3,
    sub: str = 'monkey',
    df_index=None,
    kernel_size=None,
    corr_ker: int = 4,
    control: bool = True,
    show_progress: bool = True,
    valid_sample_mask=None,
):
    if valid_sample_mask is not None:
        valid_sample_mask = np.asarray(valid_sample_mask, dtype=bool)
        if valid_sample_mask.shape != (scores.shape[0],):
            raise ValueError(
                'valid_sample_mask must contain one boolean per score sample: '
                f'got {valid_sample_mask.shape} for {scores.shape[0]} scores'
            )
    inputs = prepare_eye_metric_inputs(
        eyex, eyey, s_, inds, df_index, sub=sub,
        metric_tiles=n_tiles_eye, sac_tiles=n_tiles_eye, include_sac=False
    )
    corr = []
    shuf_corr = []
    shuf_obj_corr = []
    records = tqdm(inputs.metric_records) if show_progress else inputs.metric_records
    for record in records:
        if valid_sample_mask is not None and not valid_sample_mask[record.sample_index]:
            continue
        R = scores[record.sample_index]
        if not np.all(np.isfinite(R)):
            continue
        corr.append(_peak_cross_correlation(record.eye_heat, R.reshape(16, 14), kernel_size, corr_ker))
        if control:
            R_shuf = R.copy()
            np.random.shuffle(R_shuf)
            shuf_corr.append(_peak_cross_correlation(record.eye_heat, R_shuf.reshape(16, 14), kernel_size, corr_ker))
            R_obj_shuf = R.copy()
            if record.obj_tok0.size > 0:
                tokind_shuf = record.obj_tok0.copy()
                np.random.shuffle(tokind_shuf)
                R_obj_shuf[record.obj_tok0] = R_obj_shuf[tokind_shuf]
            shuf_obj_corr.append(_peak_cross_correlation(record.eye_heat, R_obj_shuf.reshape(16, 14), kernel_size, corr_ker))
    if control:
        return corr, shuf_corr, shuf_obj_corr
    return corr


def compute_sac_time_distribution_from_scores(
    eyex,
    eyey,
    inds,
    scores: np.ndarray,
    n_tiles_eye: int = 15,
    sub: str = 'monkey',
    df_index=None,
):
    eyes_xy = np.column_stack((eyex, eyey))
    d = [[] for _ in range(5)]
    records = []
    for i, vector_ind in _valid_eye_sample_indices(inds, df_index, n_tiles_eye, sub):
        eyes_ = _sample_eyes_from_xy(eyes_xy, vector_ind + 25, n_tiles_eye, sub, keeplen=True)
        if eyes_ is None:
            continue
        records.append(SacTimeRecord(sample_index=i, eyes=eyes_))
    for record in tqdm(records):
        score = scores[record.sample_index]
        if not np.all(np.isfinite(score)):
            continue
        for j, dist in enumerate(_top5_sac_distances(score, record.eyes)):
            d[j].append(dist)
    return np.array([np.array(x) for x in d])


def compute_weightmap_batched(model, s_template, a_template, juncs, pac_tile, walkable, batch_size: int = 512, softmax: bool = False):
    was_training = model.training
    model.eval()
    walk_y, walk_x = np.where(walkable == 1)
    obj_ind = np.concatenate((range(1, 16), range(18, 33)))
    moves = [np.array([0, -1]), np.array([-1, 0]), np.array([1, 0]), np.array([0, 1])]
    attn_weight_map = []
    attn_maze_comp = []

    def run_states(states):
        out = []
        with torch.inference_mode():
            for start, end in _batch_ranges(len(states), batch_size):
                batch = torch.cat(states[start:end], dim=0)
                action = a_template[:1].long().expand(batch.shape[0])
                _, _ = model((batch, action), register_hook=True)
                A = []
                for blk in model.encode:
                    cam = blk.attn.get_attention_map() if softmax else blk.attn.get_unnormed_attn_map()
                    A.append(deformat(cam))
                out.append(A[1][:, :, 0, 1:])
        return np.concatenate(out, axis=0)

    try:
        for junc in tqdm(juncs):
            tmp_junc = []
            tmp_maze_j = []
            for move in moves:
                pac = junc + move
                pac1 = pac + move
                if pac_tile[pac[1], pac[0]] != 1:
                    continue
                s0 = torch.zeros_like(s_template[0:1])
                s0[..., 0] = s0[..., 17] = s_template[0, ..., 0]
                s0[0, pac[1], pac[0], 33] = 1
                s0[0, pac1[1], pac1[0], 16] = 1
                maze_attn = run_states([s0])[0]
                tmp_maze_j.append(maze_attn)
                dir_obj = []
                for obj in obj_ind:
                    obj_attn = []
                    for start, end in _batch_ranges(len(walk_y), batch_size):
                        states = []
                        for obj_y, obj_x in zip(walk_y[start:end], walk_x[start:end]):
                            s1 = s0.clone()
                            s1[0, obj_y, obj_x, obj] = 1
                            states.append(s1)
                        obj_attn.append(run_states(states))
                    dir_obj.append(np.concatenate(obj_attn, axis=0))
                tmp_junc.append(dir_obj)
            attn_weight_map.append(np.array(tmp_junc))
            attn_maze_comp.append(np.array(tmp_maze_j))
    finally:
        if was_training:
            model.train()
    return attn_weight_map, attn_maze_comp


def derive_weightmap_features(AttnWeightMap, AttnMazeComp, walkable, configs):
    patchID = np.repeat(np.repeat(np.arange(0, 224).reshape(16, 14), 2, axis=0), 2, axis=1)
    patchID = patchID[walkable == 1]
    walk_y, walk_x = np.where(walkable == 1)
    p = np.array([coor2tokind((obj_x, obj_y)) for obj_y, obj_x in zip(walk_y, walk_x)])
    attnWM = []
    attnWM_nospatial = []
    attnWM_nospatial_mean = []
    for j, awm in enumerate(AttnWeightMap):
        attnWM.append(einops.rearrange(([awm[:, :, i, :, p[i] - 1] for i in range(len(p))]), 't d f h->d h t f'))
        attnWM_nospatial.append(einops.rearrange(([awm[:, :, i, :, p[i] - 1] - AttnMazeComp[j][:, np.newaxis, :, p[i] - 1] for i in range(len(p))]), 't d f h->d h t f'))
        tmp = einops.rearrange(([awm[:, :, i, :, p[i] - 1] - AttnMazeComp[j][:, np.newaxis, :, p[i] - 1] for i in range(len(p))]), 't d f h->d h t f')
        for i_p in np.unique(patchID):
            tmp[:, :, patchID == i_p, :] = tmp[:, :, patchID == i_p, :].mean(2, keepdims=True)
        attnWM_nospatial_mean.append(tmp)
    return patchID, p, attnWM, attnWM_nospatial, attnWM_nospatial_mean


def record_stage(name: str, start_time: float, forward_count: Optional[int] = None, batch_size: Optional[int] = None):
    elapsed = time.perf_counter() - start_time
    parts = [f'{name}: {elapsed:.2f}s']
    if forward_count is not None:
        parts.append(f'forwards={forward_count}')
    if batch_size is not None:
        parts.append(f'batch_size={batch_size}')
    if torch.cuda.is_available():
        parts.append(f'cuda_max_mem_mb={torch.cuda.max_memory_allocated() / 1024 ** 2:.1f}')
    print(' | '.join(parts))


def _concat_prepare_data_outputs(outputs):
    if len(outputs) == 0:
        raise ValueError('No prepare_data outputs to concatenate')
    game_info = np.vstack([x[0] for x in outputs])
    action = np.hstack([x[1] for x in outputs])
    inds = np.vstack([x[2] for x in outputs])
    observation = torch.cat([x[3] for x in outputs], dim=0)
    s_ = torch.cat([x[4] for x in outputs], dim=0)
    action_n = np.hstack([x[5] for x in outputs])
    s_gpu = torch.cat([x[6] for x in outputs], dim=0)
    action_gpu = torch.cat([x[7] for x in outputs], dim=0)
    return game_info, action, inds, observation, s_, action_n, s_gpu, action_gpu


def prepare_concat_data(sess, DataPath, boarddata_path, del_index=None, device='cuda'):
    outputs = []
    for i_dataset in sess:
        print(f'loading: {i_dataset}-th session')
        outputs.append(prepare_data(i_dataset, DataPath, boarddata_path, device=device))
    return _concat_prepare_data_outputs(outputs)


def require_model_ln(model_ln):
    if model_ln is None:
        raise ValueError('A linearized model is required for this analysis, but model_ln is None')


def first_layer_cls_attention(model, X):
    B, H, W, D = X.shape
    x = emb_pe_cls(model, X)
    block = model.encode[0]
    x = block.norm1(x)
    B, N, C = x.shape
    attn_mod = block.attn
    qkv = attn_mod.qkv(x).reshape(B, N, 3, attn_mod.num_heads, C // attn_mod.num_heads).permute(2, 0, 3, 1, 4)
    q, k = qkv[0], qkv[1]
    attn = (q[:, :, 0:1, :].float() @ k.float().transpose(-2, -1)) * attn_mod.scale
    if attn_mod.causal:
        mask = (torch.arange(N, device=x.device) > 0).view(1, 1, 1, N)
        attn = attn.masked_fill(mask, -1e9)
    return attn.softmax(dim=-1)[:, :, 0, :]


def _mean_bottomup_attention_batch_stats(X, cls_attn):
    if X.shape[1] != 32 or X.shape[2] != 28:
        raise ValueError(f'Expected board shape (32, 28), got {tuple(X.shape[1:3])}')
    if cls_attn.shape[-1] != 225:
        raise ValueError(f'Expected 225 CLS attention tokens, got {cls_attn.shape[-1]}')

    device = X.device
    token_map = torch.arange(1, 225, device=device, dtype=torch.long).reshape(16, 14)
    token_map = token_map.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1)
    feat_idx = torch.stack((
        torch.arange(1, 17, device=device, dtype=torch.long),
        torch.arange(18, 34, device=device, dtype=torch.long),
    ), dim=1)
    mask = X[..., feat_idx].eq(1)
    tile_attn = cls_attn[:, :, token_map]
    feat_attn = tile_attn.unsqueeze(-1).unsqueeze(-1)
    feature_mask = mask.unsqueeze(1)
    sums = (feat_attn * feature_mask).sum(dim=(0, 2, 3, 5), dtype=torch.float64)
    counts = feature_mask.sum(dim=(0, 2, 3, 5)).expand_as(sums)
    return deformat(sums), deformat(counts).astype(float)


def _mean_bottomup_attention_batch_values(X, cls_attn):
    if X.shape[1] != 32 or X.shape[2] != 28:
        raise ValueError(f'Expected board shape (32, 28), got {tuple(X.shape[1:3])}')
    if cls_attn.shape[-1] != 225:
        raise ValueError(f'Expected 225 CLS attention tokens, got {cls_attn.shape[-1]}')

    device = X.device
    token_map = torch.arange(1, 225, device=device, dtype=torch.long).reshape(16, 14)
    token_map = token_map.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1)
    feat_idx = torch.stack((
        torch.arange(1, 17, device=device, dtype=torch.long),
        torch.arange(18, 34, device=device, dtype=torch.long),
    ), dim=1)
    mask_count = deformat(X[..., feat_idx].eq(1).sum(dim=-1)).astype(np.int16)
    tile_attn = cls_attn[:, :, token_map]
    feat_attn = deformat(tile_attn).astype(np.float32)
    return [
        [
            np.repeat(feat_attn[:, i_head].ravel(), mask_count[..., i_feat].ravel())
            for i_feat in range(16)
        ]
        for i_head in range(2)
    ]


def _bounded_value_parts_append(parts, values, max_values):
    parts.append(values)
    total = sum(x.shape[0] for x in parts)
    if total <= max_values * 2:
        return parts
    merged = np.concatenate(parts)
    if merged.shape[0] > max_values:
        idx = np.linspace(0, merged.shape[0] - 1, max_values).astype(int)
        merged = merged[idx]
    return [merged]


def compute_mean_bottomup_attention(model, gamedata_path, device='cuda', n_sessions=135, batch_size=128,
                                    collect_values=True, value_sample_limit=200000, by_head=False):
    if value_sample_limit is not None and value_sample_limit <= 0:
        raise ValueError(f'value_sample_limit must be positive or None, got {value_sample_limit}')
    was_training = model.training
    model.eval()
    attn_sum = np.zeros((2, 16))
    f_count = np.zeros((2, 16))
    value_parts = [[[] for _ in range(16)] for _ in range(2)] if collect_values else None
    try:
        with torch.inference_mode():
            for i_boardfile in tqdm(
                range(n_sessions),
                desc='mean_bottomup sessions',
                dynamic_ncols=True,
                mininterval=1.0,
                file=sys.stdout,
            ):
                _, _, _, _, _, _, s_, _ = prepare_data(i_boardfile, gamedata_path, '', device=device)
                for i in range(0, ceil(s_.shape[0] / batch_size) * batch_size, batch_size):
                    X = s_[i:i + batch_size]
                    cls_attn = first_layer_cls_attention(model, X)
                    batch_sum, batch_count = _mean_bottomup_attention_batch_stats(X, cls_attn)
                    attn_sum += batch_sum
                    f_count += batch_count
                    if collect_values:
                        batch_values = _mean_bottomup_attention_batch_values(X, cls_attn)
                        for i_head in range(2):
                            for i_feat, values in enumerate(batch_values[i_head]):
                                if value_sample_limit is None:
                                    value_parts[i_head][i_feat].append(values)
                                else:
                                    value_parts[i_head][i_feat] = _bounded_value_parts_append(
                                        value_parts[i_head][i_feat], values, value_sample_limit
                                    )
    finally:
        if was_training:
            model.train()
    attn_mean = attn_sum / np.clip(f_count, 1e-9, np.inf)
    if collect_values:
        attn_values = [[None for _ in range(16)] for _ in range(2)]
        for i_head in range(2):
            for i_feat, parts in enumerate(value_parts[i_head]):
                values = np.concatenate(parts) if parts else np.array([], dtype=np.float32)
                if value_sample_limit is not None and values.shape[0] > value_sample_limit:
                    idx = np.linspace(0, values.shape[0] - 1, value_sample_limit).astype(int)
                    values = values[idx]
                attn_values[i_head][i_feat] = values
        payload = {
            'version': 3 if value_sample_limit is None else 2,
            'attn_mean_by_head': attn_mean,
            'feature_count_by_head': f_count,
            'attn_values_by_head': attn_values,
            'value_sample_limit': value_sample_limit,
        }
        if by_head:
            return payload
        legacy_head_index = np.array([1] * 15 + [0])
        feature_index = np.arange(16)
        return (
            attn_mean[legacy_head_index, feature_index],
            f_count[legacy_head_index, feature_index],
            [attn_values[i_head][i_feat] for i_head, i_feat in zip(legacy_head_index, feature_index)],
        )
    if by_head:
        return {
            'version': 3 if value_sample_limit is None else 2,
            'attn_mean_by_head': attn_mean,
            'feature_count_by_head': f_count,
            'value_sample_limit': value_sample_limit,
        }
    legacy_head_index = np.array([1] * 15 + [0])
    feature_index = np.arange(16)
    return attn_mean[legacy_head_index, feature_index], f_count[legacy_head_index, feature_index]


def compute_linearized_l1_corr(model, model_ln, fns_eye, fns_board, gamedata_path, device='cuda'):
    require_model_ln(model_ln)
    was_training = model.training
    was_training_ln = model_ln.training
    model.eval()
    model_ln.eval()
    l1_corr = [[], []]
    try:
        with torch.inference_mode():
            for ifile, fn in enumerate(fns_eye):
                matches = np.where([fn[:18] in x for x in fns_board])[0]
                if len(matches) == 0:
                    print(f'{ifile} skipped')
                    continue
                i_boardfile = matches[0]
                _, _, _, _, _, _, s_, a_ = prepare_data(i_boardfile, '', gamedata_path, device=device)
                attn0 = get_allattn(model, s_, a_)
                attn1 = get_allattn(model_ln, s_, a_)
                l1_corr[0].extend([np.corrcoef(x[0], y[0])[0, 1] for x, y in zip(attn0, attn1)])
                l1_corr[1].extend([np.corrcoef(x[1], y[1])[0, 1] for x, y in zip(attn0, attn1)])
    finally:
        if was_training:
            model.train()
        if was_training_ln:
            model_ln.train()
    return [np.array(x) for x in l1_corr]


def average_l1_kernel_over_patch_positions(ker_feat):
    """Average the four within-patch positions while retaining frame-feature channels."""
    ker_feat = np.asarray(ker_feat)
    if ker_feat.ndim != 2:
        raise ValueError(f'Expected a 2D L1 attention kernel, got shape {ker_feat.shape}')
    if ker_feat.shape[1] % 4 != 0:
        raise ValueError(
            'Cannot average L1 kernel over patch positions because its channel dimension '
            f'is not divisible by four: {ker_feat.shape}'
        )
    kernel_by_position = ker_feat.reshape(ker_feat.shape[0], 4, -1)
    position_average = kernel_by_position.mean(axis=1, keepdims=True)
    return np.broadcast_to(position_average, kernel_by_position.shape).reshape(ker_feat.shape).copy()


def compute_linearized_reconstruction_terms(model, model_ln, s_ref, a_ref,
                                            average_patch_positions=False):
    require_model_ln(model_ln)
    was_training = model.training
    was_training_ln = model_ln.training
    model.eval()
    model_ln.eval()
    lnrA = [[], []]
    oriA = [[], []]
    try:
        with torch.inference_mode():
            ker_feat = np.array(attn_ker_feat(model_ln))
            if average_patch_positions:
                ker_feat = average_l1_kernel_over_patch_positions(ker_feat)
            a_ori = get_allattn(model, s_ref, a_ref, softmax=False)
            b_attn_last = None
            for i in range(s_ref.shape[0]):
                X = s_ref[i:i + 1, ...]
                b_attn = attn_baseline(model_ln, X, linearized_model=True)
                f_attn = feat_attn(model_ln, X, linearized_model=True)
                w_attn = [b + f for b, f in zip(b_attn, f_attn)]
                b_attn_last = b_attn
                for h in range(2):
                    lnrA[h].extend(w_attn[h])
                    oriA[h].extend(a_ori[i, h])
            scales = []
            for h in range(2):
                lr = LinearRegression()
                lr.fit(np.array(lnrA[h]).reshape(-1, 1), oriA[h])
                scales.append(lr.coef_)
            scales = np.array(scales).squeeze()
    finally:
        if was_training:
            model.train()
        if was_training_ln:
            model_ln.train()
    return ker_feat, np.array(b_attn_last), scales


def _first_matching_board_index(eye_filename, fns_board):
    prefix = eye_filename[:18]
    for i_boardfile, board_filename in enumerate(fns_board):
        if prefix in board_filename:
            return i_boardfile
    return None


def compute_condensed_model_recon_and_crosscorr(
    subject, model, model_ln, configs, fns_eye, fns_board, eyedata_path,
    gamedata_path, intermediate_data_path, recon_sharemapWM, AttnMazeComp,
    model_paras, walkable, device='cuda', linear_terms=None,
    include_recon=True, include_crosscorr=True, return_shuffle_dist=False,
    return_matched_original_cat0=False, original_attn_batch_size=128,
):
    if return_matched_original_cat0 and not include_crosscorr:
        raise ValueError('return_matched_original_cat0 requires include_crosscorr=True')
    if linear_terms is None:
        _, _, _, _, _, _, s_ref, a_ref = prepare_data(0, gamedata_path, '', device=device)
        ker_feat, b_attn, scales = compute_linearized_reconstruction_terms(
            model, model_ln, s_ref, a_ref, average_patch_positions=True
        )
    else:
        ker_feat = linear_terms['ker_feat']
        b_attn = linear_terms['b_attn']
        scales = linear_terms['scales']

    d_rolloutrecon_smo = [[] for _ in range(1)] if include_recon else None
    d_shuf_rolloutrecon_smo = [[] for _ in range(1)] if return_shuffle_dist else None
    corr_recon = [] if include_crosscorr else None
    corr_original_cat0 = [] if return_matched_original_cat0 else None
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            iterator = tqdm(
                list(enumerate(fns_eye)),
                desc='condensed recon/crosscorr sessions',
                dynamic_ncols=True,
                mininterval=1.0,
                file=sys.stdout,
            )
            for i_file, fn in iterator:
                i_boardfile = _first_matching_board_index(fn, fns_board)
                if i_boardfile is None:
                    print(f'{i_file} skipped')
                    continue
                _, _, inds, _, _, _, s_, a_ = prepare_data(i_boardfile, '', gamedata_path, device=device)
                with open(os.path.join(eyedata_path, fn), 'rb') as f:
                    eyes, df_ind = pickle.load(f)
                eyex, eyey = eyes.T
                wall = np.pad(deformat(s_[0, :, :, 0]), ((2, 2), (0, 0)))
                reconl2 = recon_l2attn_multilinear(
                    recon_sharemapWM, AttnMazeComp, model_paras, s_, a_, walkable=walkable
                )
                reconl2 = deformat(torch.as_tensor(reconl2).softmax(-1))
                rollout_recon = recon_attn(
                    [], [], None, s_, a_, ker_feat, b_attn, i_model=None,
                    walkable=walkable, scale=scales, l2attn_recon=reconl2,
                    monkey=subject, datapath=intermediate_data_path
                )
                original_rollout = None
                if return_matched_original_cat0:
                    original_rollout = compute_attention_cache(
                        model, s_, a_, batch_size=original_attn_batch_size, softmax=True
                    ).rollout
                session_corr = None
                if include_recon and include_crosscorr:
                    dist_nonempty, session_corr = compute_nonempty_dist_and_heatmap_from_scores(
                        eyex + 0.5, eyey - 1.5, s_, inds, rollout_recon,
                        configs, wall, n_tiles_eye=3, sub='monkey',
                        df_index=df_ind, kernel_size=None, corr_ker=4, control=True
                    )
                    d_rolloutrecon_smo[0].append(dist_nonempty)
                    if return_shuffle_dist:
                        d_shuf_rolloutrecon_smo[0].append(
                            compute_eye_metrics_from_scores(
                                eyex + 0.5, eyey - 1.5, s_, a_, inds, rollout_recon,
                                configs, wall, n_tiles_eye=3, sub='monkey',
                                df_index=df_ind, nonempty_only=True, shuffle=True, show_progress=False,
                            )
                        )
                    corr_recon.append(session_corr)
                elif include_recon:
                    d_rolloutrecon_smo[0].append(
                        compute_eye_metrics_from_scores(
                            eyex + 0.5, eyey - 1.5, s_, a_, inds, rollout_recon,
                            configs, wall, n_tiles_eye=3, sub='monkey',
                            df_index=df_ind, nonempty_only=True, show_progress=False
                        )
                    )
                    if return_shuffle_dist:
                        d_shuf_rolloutrecon_smo[0].append(
                            compute_eye_metrics_from_scores(
                                eyex + 0.5, eyey - 1.5, s_, a_, inds, rollout_recon,
                                configs, wall, n_tiles_eye=3, sub='monkey',
                                df_index=df_ind, nonempty_only=True, shuffle=True, show_progress=False,
                            )
                        )
                elif include_crosscorr:
                    session_corr = compute_heatmap_correlation_from_scores(
                        eyex + 0.5, eyey - 1.5, s_, inds, rollout_recon,
                        n_tiles_eye=3, sub='monkey', df_index=df_ind,
                        kernel_size=None, corr_ker=4, control=True,
                        show_progress=False
                    )
                    corr_recon.append(session_corr)
                if return_matched_original_cat0:
                    valid_reconstructed_samples = np.all(np.isfinite(rollout_recon), axis=1)
                    session_original_cat0 = compute_heatmap_correlation_from_scores(
                        eyex + 0.5, eyey - 1.5, s_, inds, original_rollout,
                        n_tiles_eye=3, sub='monkey', df_index=df_ind,
                        kernel_size=None, corr_ker=4, control=False,
                        show_progress=False, valid_sample_mask=valid_reconstructed_samples,
                    )
                    if len(session_corr[0]) != len(session_original_cat0):
                        raise ValueError(
                            f'Paired cross-correlation sample count mismatch for {fn}: '
                            f'{len(session_corr[0])} reconstructed versus {len(session_original_cat0)} original'
                        )
                    corr_original_cat0.append(session_original_cat0)
    finally:
        if was_training:
            model.train()

    crosscorr_result = None
    if include_crosscorr:
        crss_corr_recon = np.array([np.concatenate([np.array(x[i]) for x in corr_recon]) for i in range(3)])
        if return_matched_original_cat0:
            original_cat0_matched = np.concatenate([np.asarray(x) for x in corr_original_cat0])
            if original_cat0_matched.shape != (crss_corr_recon.shape[1],):
                raise ValueError(
                    'Paired cross-correlation sample count mismatch after concatenation: '
                    f'{crss_corr_recon.shape[1]} reconstructed versus {original_cat0_matched.shape[0]} original'
                )
            crosscorr_result = {
                'version': 2,
                'reconstructed': crss_corr_recon,
                'original_cat0_matched': original_cat0_matched,
                'n_paired_samples': int(crss_corr_recon.shape[1]),
                'original_cat0_definition': (
                    'Full-model attention-rollout Cat0 evaluated only for samples with finite reconstructed scores'
                ),
            }
        else:
            crosscorr_result = crss_corr_recon
    terms = {
        'ker_feat': ker_feat,
        'b_attn': b_attn,
        'scales': scales,
        'l1_kernel_mode': 'spatial_average_keep_time',
    }
    if return_shuffle_dist:
        return d_rolloutrecon_smo, d_shuf_rolloutrecon_smo, crosscorr_result, terms
    return d_rolloutrecon_smo, crosscorr_result, terms











def compute_reviewer_response_accuracy(model, test_sess, data_path, gamedata_subdir, device='cuda', batch_size=128):
    _, _, _, _, _, _, s_gpu, action_gpu = prepare_concat_data(
        test_sess, data_path, gamedata_subdir, del_index=None, device=device
    )
    was_training = model.training
    model.eval()
    accs = []
    try:
        with torch.inference_mode():
            s_repfram = s_gpu.clone()
            s_repfram[..., :17] = s_repfram[..., 17:]
            correct = []
            for i in range(0, ceil(s_repfram.shape[0] / batch_size) * batch_size, batch_size):
                topind = np.minimum(i + batch_size, s_repfram.shape[0])
                dat1 = s_repfram[i:topind, ...], action_gpu[i:topind].long()
                y, _ = model(dat1)
                correct.extend(y.argmax(1) == dat1[1])
            accs.append(np.mean(deformat(correct)))

            s_repfram = s_gpu.clone()
            s_repfram[..., :16] = s_repfram[..., 17:33]
            correct = []
            for i in range(0, ceil(s_repfram.shape[0] / batch_size) * batch_size, batch_size):
                topind = np.minimum(i + batch_size, s_repfram.shape[0])
                dat1 = s_repfram[i:topind, ...], action_gpu[i:topind].long()
                y, _ = model(dat1)
                correct.extend(y.argmax(1) == dat1[1])
            accs.append(np.mean(deformat(correct)))

            correct = []
            for i in range(0, ceil(s_gpu.shape[0] / batch_size) * batch_size, batch_size):
                topind = np.minimum(i + batch_size, s_gpu.shape[0])
                dat1 = s_gpu[i:topind, ...], action_gpu[i:topind].long()
                y, _ = model(dat1)
                correct.extend(y.argmax(1) == dat1[1])
            accs.append(np.mean(deformat(correct)))
    finally:
        if was_training:
            model.train()
    return np.array(accs)




def compute_human_model_cache_twoframe_nonmaze_pacman_excluded(
        subject, model, configs, fns_board, fns_eye_humexp, eyedata_humexp_path,
        human_data_path, gamedata_path, device='cuda', rollout_batch_size=128):
    if subject != 'omega':
        raise ValueError('Human-model figure cache is only defined for subject omega')
    _, _, board_inds, _, _, _, s_, a_ = prepare_data(22, gamedata_path, '', device=device)
    board_inds = np.array(board_inds)
    fn = [x for x in fns_eye_humexp if x[:18] in fns_board[22]]
    if len(fn) == 0:
        raise FileNotFoundError(f'No human experiment eye file matches board session {fns_board[22]}')
    with open(os.path.join(eyedata_humexp_path, fn[0]), 'rb') as f:
        eyes, df_ind = pickle.load(f)
    eyex, eyey = eyes.T

    human_files = [
        filename for filename in sorted(os.listdir(human_data_path))
        if os.path.isfile(os.path.join(human_data_path, filename))
    ]
    if not human_files:
        raise FileNotFoundError(f'No human data files found in {human_data_path}')

    human_attn = []
    human_sampleindices = []
    for filename in human_files:
        with open(os.path.join(human_data_path, filename), 'rb') as file:
            humandata = pickle.load(file)
        human_attn.append(humandata[0])
        human_sampleindices.append(humandata[3])

    dist_h, jac_sim, heatmap_similarity, similarity_boxplot, retained_sampleindices, metadata = (
        human_rating_accuracy_match_size_twoframe_nonmaze_pacman_excluded(
            human_attn, human_sampleindices, eyex, eyey, df_ind, model, configs,
            s_, a_, board_inds, n_tiles_eye=3, rollout_batch_size=rollout_batch_size
        )
    )
    return {
        'version': 4,
        'dist_h': dist_h,
        'jac_sim': jac_sim,
        'heatmap_similarity': heatmap_similarity,
        'similarity_boxplot': similarity_boxplot,
        'n_sub': len(human_attn),
        'human_files': human_files,
        'retained_sampleindices': retained_sampleindices,
        'metadata': metadata,
    }

# Analysis, shared-map solver, and reconstruction helpers relocated from main.py.

def run_correlation_stage(subject, model, configs, fns_board, fns_eye, fns_js, lookup,
                          eyedata_path, gamedata_path, jsdata_path, intermediate_data_path,
                          attn_batch_size, eye_metric_workers, manip_batch_size, device):
    d_rollout = []
    d_shuf = []
    d_rollout_nonempty = []
    d_shuf_nonempty = []
    d_top5_time = []
    t_js = []
    corr_rollout = []
    all_terms = []
    Ar_all = []
    A_all = []
    manip_corrs = [[] for _ in range(5)]
    nonempty_tok = []
    total_forwards = 0
    stage_t0 = time.perf_counter()

    for ifile, fn in enumerate(fns_eye):
        prefix = fn[:18]
        if prefix not in lookup.board_by_prefix:
            print(f'{ifile} skipped')
            continue
        i_boardfile = lookup.board_by_prefix[prefix]
        print(f'correlation session {ifile}: board={i_boardfile}, prefix={prefix}')
        bundle = load_session_bundle(
            i_boardfile, fns_board, fns_eye, fns_js, lookup,
            gamedata_path, eyedata_path, jsdata_path, device=device
        )
        if bundle.eyes is None or bundle.df_ind is None or bundle.joystick is None:
            raise ValueError(f'Missing eye or joystick data for {prefix}')
        eyex, eyey = bundle.eyes.T

        cache = compute_attention_cache(
            model, bundle.s_gpu, bundle.action_gpu,
            batch_size=attn_batch_size, softmax=True
        )
        total_forwards += cache.forward_count
        scores = cache.rollout
        if scores.shape[0] != bundle.s_gpu.shape[0]:
            raise ValueError(f'Attention cache shape mismatch for {prefix}: {scores.shape[0]} vs {bundle.s_gpu.shape[0]}')

        shufind = np.random.permutation(scores.shape[0])
        eye_inputs = prepare_eye_metric_inputs(
            eyex + 0.5, eyey - 1.5, bundle.s_gpu, bundle.inds, bundle.df_ind,
            sub='monkey', metric_tiles=3, sac_tiles=15
        )
        eye_metrics = compute_session_eye_metrics(
            scores, eye_inputs, shuffled_scores=scores[shufind],
            kernel_size=None, corr_ker=4, n_workers=eye_metric_workers
        )
        d_rollout.append(eye_metrics['d_rollout'])
        d_shuf.append(eye_metrics['d_shuf'])
        d_rollout_nonempty.append(eye_metrics['d_rollout_nonempty'])
        d_shuf_nonempty.append(eye_metrics['d_shuf_nonempty'])
        d_top5_time.append(eye_metrics['d_top5_time'])

        js_time, skip_junc = sample_joysticktime(bundle.joystick, deformat(bundle.action_gpu), bundle.inds)
        t_js.append(np.array(js_time))
        corr_rollout.append(eye_metrics['corr_rollout'])
        all_terms.append(cache.rollout_terms)
        Ar_all.append(cache.rollout_by_layer)
        A_all.append(cache.raw_head_attn)

        corr_maze, corr_0, corr_randompacman, corr_junction, corr_isolatecls = manipulation_experiments_batched(
            bundle.s_gpu, bundle.action_gpu, model, non_empty=True, configs=configs, batch_size=manip_batch_size
        )
        manip_corrs[0].append(corr_maze)
        manip_corrs[1].append(corr_0)
        manip_corrs[2].append(corr_randompacman)
        manip_corrs[3].append(corr_junction)
        manip_corrs[4].append(corr_isolatecls)

        objsum = bundle.s_gpu[..., 1:17].sum(-1) + bundle.s_gpu[..., 18:].sum(-1)
        nonempty_tok.append([
            np.unique(coor2tokind(np.flipud(np.stack(np.where(deformat(x > 0))))))
            for x in objsum
        ])

    payload = [
        d_rollout, d_shuf, d_rollout_nonempty, d_shuf_nonempty, d_top5_time, t_js,
        corr_rollout, all_terms, Ar_all, A_all, manip_corrs, nonempty_tok
    ]
    record_stage('correlation', stage_t0, forward_count=total_forwards, batch_size=attn_batch_size)
    return payload

def generate_objattn_dataset(subject, dataset, sess, model, configs, gamedata_path, intermediate_data_path,
                             attnWM_nospatial_mean, AttnMazeComp, walkable, attn_batch_size, device):
    game_info, action, inds, observation, _, _, s_gpu, action_gpu = prepare_concat_data(
        sess, '', gamedata_path, del_index=None, device=device
    )
    s_cpu = deformat(s_gpu)
    cache = compute_attention_cache(
        model, s_gpu, torch.ones(s_gpu.shape[0], device=s_gpu.device).long(),
        batch_size=attn_batch_size, softmax=False
    )
    attn_all = cache.layer_head_attn
    feat_ind = np.concatenate((range(1, 17), range(18, 34)))
    obj_ind = np.concatenate((range(1, 16), range(18, 33)))
    wl_t = np.fliplr(np.array(np.where(walkable == 1)).T)
    wl_p = set([coor2tokind(pos) for pos in wl_t])

    p_attn_samples = []
    o_attn_samples = []
    p_attn_ori = []
    s_gen = []
    i_patch = []
    n_obj = []
    pac1 = []
    pac2 = []
    n_overlap = []

    for i in tqdm(range(s_cpu.shape[0])):
        j, ith_dir = find_dir(s_cpu[i], walkable)
        if ith_dir == -1:
            continue
        non_emp_t = np.fliplr(np.array(np.where(s_cpu[i][..., feat_ind].sum(-1) > 0)).T)
        non_emp_p = set([coor2tokind(pos) for pos in non_emp_t])
        n_o = einops.rearrange(s_cpu[i][..., feat_ind].sum(-1), '(h p1) (w p2)-> (h w) (p1 p2)', p1=2, p2=2).sum(-1)
        pac1_p = einops.rearrange(s_cpu[i][..., 14], '(h p1) (w p2)-> (h w) (p1 p2)', p1=2, p2=2).sum(-1)
        pac2_p = einops.rearrange(s_cpu[i][..., 29], '(h p1) (w p2)-> (h w) (p1 p2)', p1=2, p2=2).sum(-1)
        n_ovl = einops.rearrange(s_cpu[i][..., feat_ind].sum(-1), '(h p1) (w p2)-> (h w) (p1 p2)', p1=2, p2=2) - 1
        n_ovl[n_ovl < 0] = 0
        n_ovl = n_ovl.sum(-1)

        weightmap_nosp_mean = np.array([[walkable2map(y[:, k], walkable) for k in range(y.shape[1])] for y in attnWM_nospatial_mean[j][ith_dir]])
        weightmap_nosp_mean = einops.rearrange(weightmap_nosp_mean, 'head obj height width->head height width obj')
        obj_weight = s_cpu[i:i+1, ..., obj_ind] * weightmap_nosp_mean
        ol_obj = ((((s_cpu[i:i+1, ..., 1:16] + s_cpu[i:i+1, ..., 18:33]) > 0) * 1).sum(-1) > 1)
        ol_obj = s_cpu[i:i+1, :, :, obj_ind] * ol_obj[..., np.newaxis] * weightmap_nosp_mean

        mazeweight_p = AttnMazeComp[j][ith_dir]
        mazeweight_t = np.array([attn_reshape(x, configs)[2:34] for x in mazeweight_p])
        mazeweight_x_obj = s_cpu[i:i+1, :, :, obj_ind] * mazeweight_t[..., np.newaxis]

        if dataset == 'train':
            if len(wl_p) > 1.5 * len(non_emp_p):
                emp_p = np.random.choice(list(wl_p.difference(non_emp_p)), len(non_emp_p) // 2, replace=False)
                sel_p = np.concatenate((emp_p, list(non_emp_p)))
            else:
                sel_p = np.array(list(wl_p))
        elif dataset == 'test':
            sel_p = np.array(list(non_emp_p))
        else:
            raise ValueError(f'Unknown dataset: {dataset}')

        state_batch = []
        obj_attn = []
        for patch in sel_p:
            s_p = s_cpu[i:i+1].copy()
            s_p[..., obj_ind] = 0
            crs = tokind2coor(patch)
            y_ = np.array(crs)[:, 1] - 2
            x_ = np.array(crs)[:, 0]
            s_p[:, y_, x_, :] = s_cpu[i:i+1, y_, x_, :]
            state_batch.append(s_p)
            obj_attn.append(np.concatenate([
                obj_weight[:, y_, x_, :],
                mazeweight_x_obj[:, y_, x_, :],
                ol_obj[:, y_, x_, :],
                mazeweight_t[:, y_, x_, np.newaxis],
            ], axis=-1))

        state_batch = torch.as_tensor(np.concatenate(state_batch, axis=0), dtype=torch.float32, device=device)
        action_batch = action_gpu[:1].long().expand(state_batch.shape[0])
        patch_attn_batches = []
        with torch.inference_mode():
            for start, end in batch_ranges(state_batch.shape[0], attn_batch_size):
                _, _ = model((state_batch[start:end], action_batch[start:end]), register_hook=True)
                A = []
                for blk in model.encode:
                    A.append(deformat(blk.attn.get_unnormed_attn_map()))
                chunk_sel = sel_p[start:end]
                raw = A[1][:, :, 0, :]
                patch_attn_batches.append(np.stack([
                    raw[k, :, patch_id] for k, patch_id in enumerate(chunk_sel)
                ], axis=0))
        patch_attn = np.concatenate(patch_attn_batches, axis=0)

        p_attn_samples.append(patch_attn)
        o_attn_samples.append(np.array(obj_attn))
        p_attn_ori.append(attn_all[i, 2:, sel_p - 1])
        s_gen.append(s_cpu[i])
        i_patch.append(sel_p - 1)
        n_obj.append(n_o[sel_p - 1])
        pac1.append(pac1_p[sel_p - 1])
        pac2.append(pac2_p[sel_p - 1])
        n_overlap.append(n_ovl[sel_p - 1])

    s_gen = np.stack(s_gen, axis=0)
    return [s_gen, p_attn_ori, p_attn_samples, o_attn_samples, i_patch, n_obj, n_overlap]

def run_weightmap_stage(subject, model, configs, gamedata_path, intermediate_data_path, juncs,
                        pac_tile, walkable, weightmap_batch_size, attn_batch_size, device):
    stage_t0 = time.perf_counter()
    _, _, _, _, _, _, s_gpu, action_gpu = prepare_data(76, '', gamedata_path, device=device)
    AttnWeightMap, AttnMazeComp = compute_weightmap_batched(
        model, s_gpu, action_gpu, juncs, pac_tile, walkable,
        batch_size=weightmap_batch_size, softmax=False
    )

    patchID, p, attnWM, attnWM_nospatial, attnWM_nospatial_mean = derive_weightmap_features(
        AttnWeightMap, AttnMazeComp, walkable, configs
    )
    sess = [np.arange(100, 112), np.arange(120, 122)]
    objattn_payloads = {}
    for d, dataset in enumerate(['train', 'test']):
        objattn_payloads[dataset] = generate_objattn_dataset(
            subject, dataset, sess[d], model, configs, gamedata_path, intermediate_data_path,
            attnWM_nospatial_mean, AttnMazeComp, walkable, attn_batch_size, device
        )
    record_stage('weightmap', stage_t0, batch_size=weightmap_batch_size)
    return AttnWeightMap, AttnMazeComp, attnWM, attnWM_nospatial, attnWM_nospatial_mean, objattn_payloads

def multilinear_model_fitting_from_payloads(selind, train_payload, test_payload, weight_decay='power'):
    model_paras = []
    rcc = []
    rcco = []
    s_gen_train, p_attn_ori_train, p_attn_samples_train, o_attn_samples_train, i_patch_train, n_obj_train, n_overlap_train = train_payload
    s_gen_test, p_attn_ori_test, p_attn_samples_test, o_attn_samples_test, i_patch_test, n_obj_test, n_overlap_test = test_payload

    for head in range(2):
        fm = attnmodel().to('cuda')
        optimizer = optim.Adam(fm.parameters(), lr=1e-2)

        batchsize = 4096
        n_ovlp = np.concatenate(n_overlap_train)
        x = np.concatenate(o_attn_samples_train, axis=0)[:, head, :, :]
        x = x[:, :, selind]
        x = np.stack((x[:, :, :-1].sum(1).sum(1), x[:, :, -1].mean(1)), axis=1)
        y = np.concatenate(p_attn_samples_train, axis=0)[:, head]
        for ep in range(1000):
            for b in range(0, x.shape[0], batchsize):
                X = torch.Tensor(x[b:b+batchsize]).to('cuda')
                Y = torch.Tensor(y[b:b+batchsize]).view(-1, 1).to('cuda')
                n_ = torch.Tensor(n_ovlp[b:b+batchsize]).view(-1, 1).to('cuda')
                y_pred, loss = fm(X, Y, n_, weight_decay=weight_decay)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if ep % 200 == 0:
                print(f'loss={deformat(loss)}')

        recon_corr_ne = []
        recon_corr_ori_ne = []
        for i in tqdm(range(s_gen_test.shape[0])):
            X = o_attn_samples_test[i][:, head, :, :]
            X = X[:, :, selind]
            X = np.stack((X[:, :, :-1].sum(1).sum(1), X[:, :, -1].mean(1)), axis=1)
            X = torch.Tensor(X).to('cuda')

            Y = p_attn_samples_test[i][:, head]
            Y = torch.Tensor(Y).view(-1, 1).to('cuda')
            n_ = torch.Tensor(n_overlap_test[i]).view(-1, 1).to('cuda')
            y_pred, loss = fm(X, Y, n_, weight_decay=weight_decay)

            y_ori = p_attn_ori_test[i][:, head]

            recon_corr_ne.append(stats.spearmanr(deformat(y_pred), deformat(Y)).statistic)
            recon_corr_ori_ne.append(stats.spearmanr(deformat(y_pred), y_ori).statistic)

        model_paras.append([deformat(fm.r0.data), deformat(fm.r.data)])
        rcc.append(np.array(recon_corr_ne))
        rcco.append(np.array(recon_corr_ori_ne))
    return model_paras, rcc, rcco

def run_multilinear_stage(train_payload, test_payload):
    stage_t0 = time.perf_counter()
    selind = np.concatenate((range(30), range(90, 91)))
    model_paras, rcc, rcco = multilinear_model_fitting_from_payloads(
        selind, train_payload, test_payload, weight_decay='power'
    )
    record_stage('multilinear', stage_t0)
    return model_paras, rcc, rcco

def normalize_and_average_latent_map(wm_304):
    centered_maps = wm_304 - wm_304.mean(axis=0, keepdims=True)
    centered_norms = np.linalg.norm(centered_maps, axis=0)
    if np.any(centered_norms == 0):
        zero_feats = np.where(centered_norms == 0)[0]
        raise ValueError(
            f'Cannot normalize zero-norm centered attention maps for features {zero_feats.tolist()}'
        )
    normalized_maps = centered_maps / centered_norms.reshape(1, -1)
    object_weights = np.linalg.norm(wm_304, axis=0)
    weight_sum = object_weights.sum()
    if weight_sum == 0:
        raise ValueError('Cannot compute normalize_and_average shared map because all raw map norms are zero')
    latent_map = (
        normalized_maps * object_weights.reshape(1, -1)
    ).sum(axis=1, keepdims=True) / weight_sum
    latent_norm = np.linalg.norm(latent_map)
    if latent_norm == 0:
        raise ValueError('Cannot normalize latent map because weighted average has zero L2 norm')
    return latent_map / latent_norm

def _linear_fit_against_latent_map(latent_map, wm_304, intercept=True):
    latent_vec = np.asarray(latent_map).reshape(-1)
    if intercept:
        design = np.column_stack([latent_vec, np.ones_like(latent_vec)])
        coef, _, _, _ = np.linalg.lstsq(design, wm_304, rcond=None)
        return coef[0], coef[1]
    denom = np.dot(latent_vec, latent_vec)
    if denom == 0:
        raise ValueError('Cannot fit map weights against a zero-norm latent map')
    return latent_vec @ wm_304 / denom, np.zeros(wm_304.shape[1])

def _rank1_shared_feature_scale(slope_rows, intercept_rows, latent_rows, intercept=True):
    slope_rows = np.asarray(slope_rows)
    intercept_rows = np.asarray(intercept_rows)
    if slope_rows.ndim != 2 or intercept_rows.ndim != 2:
        raise ValueError(f'Expected 2D slope/intercept rows, got {slope_rows.shape}, {intercept_rows.shape}')
    if slope_rows.shape != intercept_rows.shape:
        raise ValueError(f'Slope/intercept row shapes do not match: {slope_rows.shape}, {intercept_rows.shape}')

    slope_weights = np.sqrt(np.asarray([np.dot(row, row) for row in latent_rows], dtype=float))
    if np.any(slope_weights == 0):
        raise ValueError('Cannot fit shared feature scale because at least one latent map has zero norm')

    if intercept:
        intercept_weights = np.sqrt(np.asarray([len(row) for row in latent_rows], dtype=float))
        weighted_rows = np.vstack([
            slope_rows * slope_weights[:, None],
            intercept_rows * intercept_weights[:, None],
        ])
    else:
        intercept_weights = None
        weighted_rows = slope_rows * slope_weights[:, None]

    _, singular_values, vh = np.linalg.svd(weighted_rows, full_matrices=False)
    if singular_values.size == 0 or singular_values[0] == 0:
        raise ValueError('Cannot fit shared feature scale because the weighted coefficient matrix is rank zero')

    # Split the leading singular-value scale symmetrically between the shared
    # feature factor and the junction/head-specific row coefficients.
    shared_feature_scale = vh[0] * np.sqrt(singular_values[0])
    if np.nansum(shared_feature_scale) < 0:
        shared_feature_scale = -shared_feature_scale
    denom = np.dot(shared_feature_scale, shared_feature_scale)
    if denom == 0:
        raise ValueError('Cannot fit shared feature scale because the feature scale has zero norm')

    row_coefficients = weighted_rows @ shared_feature_scale / denom
    fitted_weighted_rows = row_coefficients[:, None] * shared_feature_scale[None, :]
    n_rows = slope_rows.shape[0]
    fitted_slopes = fitted_weighted_rows[:n_rows] / slope_weights[:, None]
    if intercept:
        fitted_intercepts = fitted_weighted_rows[n_rows:] / intercept_weights[:, None]
    else:
        fitted_intercepts = np.zeros_like(fitted_slopes)
    return fitted_slopes, fitted_intercepts

def run_feature_specific_weight_solver(attnWM_nospatial_mean):
    recon_sharemapWM = [np.zeros(attnWM_nospatial_mean[j].shape) for j in range(34)]
    latent_maps = []
    W_feat = [np.zeros((2, attnWM_nospatial_mean[j].shape[0], attnWM_nospatial_mean[j].shape[-1])) for j in range(34)]
    B_feat = [np.zeros((2, attnWM_nospatial_mean[j].shape[0], attnWM_nospatial_mean[j].shape[-1])) for j in range(34)]

    for j in range(34):
        n_dir = attnWM_nospatial_mean[j].shape[0]
        latent_maps.append([[None for _ in range(n_dir)] for _ in range(2)])

    records = []
    slope_rows = []
    intercept_rows = []
    latent_rows = []
    for h in tqdm(range(2), desc='feature_specific_weight'):
        for j in range(34):
            for d in range(attnWM_nospatial_mean[j].shape[0]):
                wm_304 = attnWM_nospatial_mean[j][d, h, ...]
                latent_map = normalize_and_average_latent_map(wm_304)
                slope, intercept = _linear_fit_against_latent_map(latent_map, wm_304, intercept=True)
                records.append((j, d, h))
                slope_rows.append(slope)
                intercept_rows.append(intercept)
                latent_rows.append(latent_map.squeeze())
                latent_maps[j][h][d] = latent_map

    fitted_slopes, fitted_intercepts = _rank1_shared_feature_scale(
        slope_rows, intercept_rows, latent_rows, intercept=True
    )
    for row_idx, (j, d, h) in enumerate(records):
        W_feat[j][h, d, :] = fitted_slopes[row_idx]
        B_feat[j][h, d, :] = fitted_intercepts[row_idx]
        latent_vec = latent_maps[j][h][d].squeeze()
        recon_sharemapWM[j][d, h, :, :] = (
            latent_vec.reshape(-1, 1) * fitted_slopes[row_idx].reshape(1, -1)
            + fitted_intercepts[row_idx].reshape(1, -1)
        )

    latent_maps = [np.array(latent_maps[j]) for j in range(34)]
    return recon_sharemapWM, latent_maps, W_feat, B_feat

def run_shared_map_solver(attnWM_nospatial_mean, solver_name):
    if solver_name != 'feature_specific_weight':
        raise ValueError(
            f'Unsupported shared map solver: {solver_name!r}. '
            "The current pipeline supports only 'feature_specific_weight'."
        )
    return run_feature_specific_weight_solver(attnWM_nospatial_mean)

def saved_latent_components(latentmaps_payload, j, ith_dir, head):
    _, latent_maps, W_feat, B_feat = latentmaps_payload
    latent_map = np.asarray(latent_maps[j])[head, ith_dir].squeeze()
    map_w = np.asarray(W_feat[j])[head, ith_dir].squeeze()
    map_b = np.asarray(B_feat[j])[head, ith_dir].squeeze()
    if latent_map.ndim != 1 or map_w.ndim != 1 or map_b.ndim != 1:
        raise ValueError(f'Unexpected latent component shapes: {latent_map.shape}, {map_w.shape}, {map_b.shape}')
    return latent_map, map_w, map_b

def pearson_corr_safe(x, y):
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()
    valid = (x == x) & (y == y)
    x = x[valid]
    y = y[valid]
    if x.size < 2:
        return np.nan
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return np.corrcoef(x, y)[0, 1]

def _reconstruct_weight_maps_from_pred_latent(pred_map, map_w, map_b):
    return pred_map.reshape(-1, 1) * map_w.reshape(1, -1) + map_b.reshape(1, -1)

def reconstruct_distance_from_saved_latent(dist, latentmaps, configs, AttnMazeComp, walkable):
    _, latent_maps, W_feat, B_feat = latentmaps
    lnm_weights = []
    recon_attnWM = []
    lnm_weights_sp = []
    recon_AMC = []
    for j in tqdm(range(34)):
        dmat = dist[j]
        if len(dmat.shape) == 1:
            dmat = dmat.reshape(-1, 1)
        n_dir = np.asarray(latent_maps[j]).shape[1]
        n_pos = np.asarray(latent_maps[j]).shape[2]
        _, map_w0, _ = saved_latent_components(latentmaps, j, 0, 0)
        Rawm = np.zeros((n_dir, 2, n_pos, map_w0.shape[0]))
        Ramc = np.zeros(AttnMazeComp[j].shape)
        lnmweightmat = np.zeros((n_dir, 2, dmat.shape[1] + 1))
        lnmweightmat_sp = np.zeros((AttnMazeComp[j].shape[0], 2, dmat.shape[1] + 1))
        for ith_dir in range(n_dir):
            for head in range(2):
                mc_304 = attn_reshape(AttnMazeComp[j][ith_dir, head], configs)[2:34][walkable == 1]
                lr = LinearRegression()
                lr.fit(dmat, mc_304)
                lnmweightmat_sp[ith_dir, head, :-1] = lr.coef_
                lnmweightmat_sp[ith_dir, head, -1] = lr.intercept_
                pred = walkable2map(lr.predict(dmat), walkable, fill=np.nan)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', category=RuntimeWarning)
                    tmp = np.nanmean(einops.rearrange(pred, '(nh h) (nw w)->(nh nw) (h w)', h=2, w=2), axis=-1)
                tmp[tmp != tmp] = -15
                Ramc[ith_dir, head, :] = tmp

                latent_map, map_w, map_b = saved_latent_components(latentmaps, j, ith_dir, head)
                lr.fit(dmat, latent_map)
                lnmweightmat[ith_dir, head, :-1] = lr.coef_
                lnmweightmat[ith_dir, head, -1] = lr.intercept_
                Rawm[ith_dir, head, :, :] = _reconstruct_weight_maps_from_pred_latent(lr.predict(dmat), map_w, map_b)
        lnm_weights.append(lnmweightmat)
        recon_attnWM.append(Rawm)
        lnm_weights_sp.append(lnmweightmat_sp)
        recon_AMC.append(Ramc)
    return lnm_weights, recon_attnWM, lnm_weights_sp, recon_AMC

def reconstruct_chunk_from_saved_latent(pcs, latentmaps, configs, AttnMazeComp, walkable):
    _, latent_maps, W_feat, B_feat = latentmaps
    lnm_weights = []
    recon_attnWM = []
    lnm_weights_sp = []
    recon_AMC = []
    for j in tqdm(range(34)):
        n_dir = np.asarray(latent_maps[j]).shape[1]
        n_pos = np.asarray(latent_maps[j]).shape[2]
        _, map_w0, _ = saved_latent_components(latentmaps, j, 0, 0)
        Rawm = np.zeros((n_dir, 2, n_pos, map_w0.shape[0]))
        Ramc = np.zeros(AttnMazeComp[j].shape)
        lnmweightmat = np.zeros((n_dir, 2, pcs.shape[0] + 1))
        lnmweightmat_sp = np.zeros((AttnMazeComp[j].shape[0], 2, pcs.shape[0] + 1))
        for ith_dir in range(n_dir):
            for head in range(2):
                mc_304 = attn_reshape(AttnMazeComp[j][ith_dir, head], configs)[2:34][walkable == 1]
                lr = LinearRegression()
                lr.fit(pcs.T, mc_304)
                lnmweightmat_sp[ith_dir, head, :len(lr.coef_)] = lr.coef_
                lnmweightmat_sp[ith_dir, head, -1] = lr.intercept_
                pred = walkable2map(lr.predict(pcs.T), walkable, fill=np.nan)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', category=RuntimeWarning)
                    tmp = np.nanmean(einops.rearrange(pred, '(nh h) (nw w)->(nh nw) (h w)', h=2, w=2), axis=-1)
                tmp[tmp != tmp] = -15
                Ramc[ith_dir, head, :] = tmp

                latent_map, map_w, map_b = saved_latent_components(latentmaps, j, ith_dir, head)
                lr.fit(pcs.T, latent_map)
                lnmweightmat[ith_dir, head, :len(lr.coef_)] = lr.coef_
                lnmweightmat[ith_dir, head, -1] = lr.intercept_
                Rawm[ith_dir, head, :, :] = _reconstruct_weight_maps_from_pred_latent(lr.predict(pcs.T), map_w, map_b)
        lnm_weights.append(lnmweightmat)
        recon_attnWM.append(Rawm)
        lnm_weights_sp.append(lnmweightmat_sp)
        recon_AMC.append(Ramc)
    return lnm_weights, recon_attnWM, lnm_weights_sp, recon_AMC

def cross_individual_nonempty_rank_limit(distance_by_session, label):
    if len(distance_by_session) == 0:
        raise ValueError(f'No sessions are available for {label}')

    n_samples = 0
    max_rank = 0
    vectors_by_session = []
    for i_session, session_distances in enumerate(distance_by_session):
        vectors = [np.asarray(vector, dtype=float).ravel() for vector in session_distances]
        session_max_rank = max((vector.shape[0] for vector in vectors), default=0)
        if session_max_rank == 0:
            raise ValueError(f'No nonempty-object ranks are available for {label} session {i_session}')
        vectors_by_session.append(vectors)
        n_samples += len(vectors)
        max_rank = max(max_rank, session_max_rank)

    support = np.zeros(max_rank, dtype=int)
    for i_session, vectors in enumerate(vectors_by_session):
        for i_sample, vector in enumerate(vectors):
            if not np.all(np.isfinite(vector)):
                raise ValueError(f'Non-finite distance values in {label} session {i_session} sample {i_sample}')
            support[:vector.shape[0]] += 1
    valid_rank = support > n_samples * 0.1
    if not np.any(valid_rank):
        raise ValueError(f'No rank has sufficient sample support for {label}')
    return np.where(valid_rank)[0][-1] + 1

def cross_individual_sessionwise_nonempty_rank_curves(distance_by_session, label, n_rank):
    if n_rank < 1:
        raise ValueError(f'n_rank must be positive for {label}, got {n_rank}')

    curves = []
    for i_session, session_distances in enumerate(distance_by_session):
        vectors = [np.asarray(vector, dtype=float).ravel() for vector in session_distances]
        if len(vectors) == 0:
            raise ValueError(f'No samples are available for {label} session {i_session}')
        matrix = np.full((len(vectors), n_rank), np.nan)
        for i_sample, vector in enumerate(vectors):
            if not np.all(np.isfinite(vector)):
                raise ValueError(f'Non-finite distance values in {label} session {i_session} sample {i_sample}')
            n_vector_rank = min(vector.shape[0], n_rank)
            matrix[i_sample, :n_vector_rank] = np.flip(vector)[:n_vector_rank]
        counts = np.isfinite(matrix).sum(axis=0)
        curve = np.full(n_rank, np.nan)
        valid = counts > 0
        curve[valid] = np.nansum(matrix[:, valid], axis=0) / counts[valid]
        curves.append(curve)
    return np.asarray(curves)

def sessionwise_nonempty_rank_distance_correlations(d_rollout_nonempty, d_shuf_nonempty, label):
    if len(d_rollout_nonempty) != len(d_shuf_nonempty):
        raise ValueError(
            f'Distance and shuffle session counts differ for {label}: '
            f'{len(d_rollout_nonempty)} vs {len(d_shuf_nonempty)}'
        )
    for i_session, (session_distances, session_shuffles) in enumerate(
        zip(d_rollout_nonempty, d_shuf_nonempty)
    ):
        if len(session_distances) != len(session_shuffles):
            raise ValueError(
                f'Distance and shuffle sample counts differ for {label} session {i_session}: '
                f'{len(session_distances)} vs {len(session_shuffles)}'
            )
        for i_sample, (distances, shuffled_distances) in enumerate(
            zip(session_distances, session_shuffles)
        ):
            if np.asarray(distances).shape != np.asarray(shuffled_distances).shape:
                raise ValueError(
                    f'Distance and shuffle sample shapes differ for {label} session {i_session} '
                    f'sample {i_sample}: {np.asarray(distances).shape} vs {np.asarray(shuffled_distances).shape}'
                )

    n_rank = cross_individual_nonempty_rank_limit(d_rollout_nonempty, f'{label}_model')
    n_rank_shuffle = cross_individual_nonempty_rank_limit(d_shuf_nonempty, f'{label}_shuffle')
    if n_rank != n_rank_shuffle:
        raise ValueError(f'Model and shuffle global nonempty-rank limits differ for {label}: {n_rank} vs {n_rank_shuffle}')

    model_curves = cross_individual_sessionwise_nonempty_rank_curves(
        d_rollout_nonempty, f'{label}_model', n_rank
    )
    shuffle_curves = cross_individual_sessionwise_nonempty_rank_curves(
        d_shuf_nonempty, f'{label}_shuffle', n_rank
    )
    model_correlations = []
    shuffle_correlations = []
    for i_session, (model_curve, shuffle_curve) in enumerate(zip(model_curves, shuffle_curves)):
        valid = np.isfinite(model_curve) & np.isfinite(shuffle_curve)
        if valid.sum() < 2:
            raise ValueError(f'Fewer than two supported ranks are available for {label} session {i_session}')
        ranks = np.arange(valid.sum())
        model_correlations.append(stats.spearmanr(ranks, model_curve[valid]).statistic)
        shuffle_correlations.append(stats.spearmanr(ranks, shuffle_curve[valid]).statistic)

    model_correlations = np.asarray(model_correlations, dtype=float)
    shuffle_correlations = np.asarray(shuffle_correlations, dtype=float)
    if not np.all(np.isfinite(model_correlations)) or not np.all(np.isfinite(shuffle_correlations)):
        raise ValueError(f'Non-finite session-wise Spearman correlation for {label}')
    return model_correlations, shuffle_correlations

def print_labeled_matrix(title, matrix, row_labels, column_labels):
    print(f'\n{title}')
    print('columns: ' + ' | '.join(column_labels))
    for label, values in zip(row_labels, matrix):
        print(f'{label}: ' + ' | '.join(f'{float(value):.6g}' for value in values))
