# -*- coding: utf-8 -*-
"""
Created on Thu Apr 18 20:50:27 2024

@author: lzq19
"""
# several parallel methods of computing the correlation between relevancy and fixation dwell time


import os
CodePath = 'F:/python_codes/pacman/junc_action_predict'
ModelPath = 'F:/pacman results/'
DataPath = 'F:/pacman data/'
os.chdir(CodePath)
from utils import *
from building_blocks import *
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
import pyswarms as ps
from pyswarms.utils.functions import single_obj as fx
from functools import partial
import torch
import torch.nn as nn
from sklearn.decomposition import PCA,NMF,SparseCoder,fastica,DictionaryLearning,MiniBatchDictionaryLearning,FastICA
import random
import warnings
# In[]
def prepare_data(i_dataset,DataPath,boarddata_path):
    game_info,action,inds = loaddata(i_dataset,DataPath,boarddata_path)
    observation = format_processor(label2voc(game_info),device)
    s_ = einops.rearrange(observation[:,:,2:34,:,:],'n t h w c->n h w (t c)')        
    action_n = label_encoder.fit_transform(action)
    s_gpu,action_gpu = format_processor(s_, device),format_processor(action_n, device)
    return game_info, action, inds, observation, s_, action_n,s_gpu,action_gpu
    
def prepare_concat_data(sess,DataPath,boarddata_path,del_index=None,device='cuda'):
    lists = [[] for _ in range(8)]
    
    for i_dataset in sess:
        x = prepare_data(i_dataset,DataPath,boarddata_path,device=device)
        for j in range(8):
            lists[j].append(x[j])
    for j in range(8):
        try:
            lists[j] = np.vstack(lists[j])
        except:
            try:
                lists[j] = np.hstack(lists[j])
            except:
                lists[j] = torch.cat(lists[j])
    game_info, action, inds, observation, s_, action_n,s_gpu,action_gpu = lists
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
    
    # datapath = 'F:\\pacman data\\junction_predict_human\\111111-001_2_tiles_before_junc.csv'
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
    s_gpu,action_gpu = format_processor(s_, device),format_processor(action_n, device)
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
    y,x = int(y),int(x)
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

def plot_component_contributions(norm_ratio,sortdim=0):
    clr = [[0.92156863, 0.74901961, 0.4],[0.38823529, 0.54509804, 0.55294118],[0.76470588, 0.47843137, 0.41176471]]

    sort_i = norm_ratio[sortdim,:].argsort()
    plt.figure(figsize=(10,3))
    plt.fill_between(np.arange(norm_ratio.shape[1]),0, norm_ratio[0,sort_i], 
                     color=clr[0], alpha=1)
    plt.fill_between(np.arange(norm_ratio.shape[1]), norm_ratio[0,sort_i], 
                     norm_ratio[:2,sort_i].sum(0), color=clr[1], alpha=1)
    plt.fill_between(np.arange(norm_ratio.shape[1]), norm_ratio[:2,sort_i].sum(0), 
                     norm_ratio[:,sort_i].sum(0), color=clr[2], alpha=1)
    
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
def count_access(datapath, date, junctions,monkey='omega'):
    access_counts = np.zeros((34,50,32,28))

    for i,f in tqdm(enumerate(date)):
        print(i,'/',len(date))
        if monkey=='omega':
            if f[-3:]=='csv':
                df = pd.read_csv(datapath+f)
            elif f[-6:]=='pickle':
                with open(datapath+f, 'rb') as file:
                    df = pickle.load(file)
        elif monkey=='detron':
            try:
                df = pd.read_pickle(datapath+f,compression='xz')
            except:
                print(i) 
                
        sortnum = [int(x.split('-')[0])*100000+int(x.split('-')[1])*10000+y for x,y in zip(df.DayTrial,df.Step)]
        df['sortnum'] = sortnum
        df = df.sort_values('sortnum')
        ds_df = downsample(df,interval=25)
        
        if monkey=='omega':
            x = np.array([eval(x)[0] for x in ds_df.pacmanPos])-1 
            y = np.array([eval(x)[1] for x in ds_df.pacmanPos])-3
        elif monkey=='detron':
            x = np.array([x[0] for x in ds_df.pacmanPos])-1 
            y = np.array([x[1] for x in ds_df.pacmanPos])-3
        
        for j in range(len(junctions[0])):
            juncind = np.where((x==junctions[1][j]) & (y==junctions[0][j]))[0]
            for i_sample in juncind:
                for step in range(50):
                    i_access = np.minimum(i_sample+step, len(x)-1)
                    # addpos = x[i_access], y[i_access]
                    if (x[i_access]<28) & (x[i_access]>=0):
                        access_counts[j,step,y[i_access],x[i_access]] += 1
    return access_counts
                        
def count_access_bydirection(datapath, date, junctions,monkey='omega'):
    access_counts = np.zeros((34,4,50,32,28))

    for i,f in tqdm(enumerate(date)):
        print(i,'/',len(date))
        if monkey=='omega':
            if f[-3:]=='csv':
                df = pd.read_csv(datapath+f)
            elif f[-6:]=='pickle':
                with open(datapath+f, 'rb') as file:
                    df = pickle.load(file)
        elif monkey=='detron':
            try:
                df = pd.read_pickle(datapath+f,compression='xz')
            except:
                print(i) 
                
        sortnum = [int(x.split('-')[0])*100000+int(x.split('-')[1])*10000+y for x,y in zip(df.DayTrial,df.Step)]
        df['sortnum'] = sortnum
        df = df.sort_values('sortnum')
        ds_df = downsample(df,interval=25)
        
        if monkey=='omega':
            x = np.array([eval(x)[0] for x in ds_df.pacmanPos])-1 
            y = np.array([eval(x)[1] for x in ds_df.pacmanPos])-3
        elif monkey=='detron':
            x = np.array([x[0] for x in ds_df.pacmanPos])-1 
            y = np.array([x[1] for x in ds_df.pacmanPos])-3
        
        for j in range(len(junctions[0])):
            juncind = np.where((x==junctions[1][j]) & (y==junctions[0][j]))[0]
            for i_sample in juncind:
                i_next = np.minimum(i_sample+1, len(x)-1)
                direction = -1 + ((y[i_next]-y[i_sample])>0)*1 + ((x[i_next]-x[i_sample])<0)*2 + ((x[i_next]-x[i_sample])>0)*3 + ((y[i_next]-y[i_sample])<0)*4 # 0down 1left 2right 3up
                if direction in [0,1,2,3]:
                    for step in range(50):
                        i_access = np.minimum(i_sample+step, len(x)-1)
                        # addpos = x[i_access], y[i_access]
                        if (x[i_access]<28) & (x[i_access]>=0):
                            access_counts[j,direction,step,y[i_access],x[i_access]] += 1
    return access_counts

def count_access_bycomingdir(datapath, date, junctions,monkey='omega'):
    access_counts = np.zeros((34,4,50,32,28))

    for i,f in tqdm(enumerate(date)):
        print(i,'/',len(date))
        if monkey=='omega':
            if f[-3:]=='csv':
                df = pd.read_csv(datapath+f)
            elif f[-6:]=='pickle':
                with open(datapath+f, 'rb') as file:
                    df = pickle.load(file)
        elif monkey=='detron':
            try:
                df = pd.read_pickle(datapath+f,compression='xz')
            except:
                print(i) 
                
        sortnum = [int(x.split('-')[0])*100000+int(x.split('-')[1])*10000+y for x,y in zip(df.DayTrial,df.Step)]
        df['sortnum'] = sortnum
        df = df.sort_values('sortnum')
        ds_df = downsample(df,interval=25)
        
        if monkey=='omega':
            x = np.array([eval(x)[0] for x in ds_df.pacmanPos])-1 
            y = np.array([eval(x)[1] for x in ds_df.pacmanPos])-3
        elif monkey=='detron':
            x = np.array([x[0] for x in ds_df.pacmanPos])-1 
            y = np.array([x[1] for x in ds_df.pacmanPos])-3
        
        for j in range(len(junctions[0])):
            juncind = np.where((x==junctions[1][j]) & (y==junctions[0][j]))[0]
            for i_sample in juncind:
                # i_next = np.minimum(i_sample+1, len(x)-1)
                i_prev = i_sample-1
                direction = -1 + ((y[i_sample]-y[i_prev])>0)*1 + ((x[i_sample]-x[i_prev])<0)*2 + ((x[i_sample]-x[i_prev])>0)*3 + ((y[i_sample]-y[i_prev])<0)*4 # 0down 1left 2right 3up
                if direction in [0,1,2,3]:
                    for step in range(50):
                        i_access = np.minimum(i_sample+step, len(x)-1)
                        # addpos = x[i_access], y[i_access]
                        if (x[i_access]<28) & (x[i_access]>=0):
                            access_counts[j,direction,step,y[i_access],x[i_access]] += 1
    return access_counts

                        
def SRmodel(para, X):
    a, b, c = para
    powers = np.arange(0, X.shape[1])  # Exponents from 1 to 50
    return c+a*np.sum((b ** powers) * X, axis=1)

def SR_lossfun(para, X, y):
    a,b,c = para
    predictions = SRmodel(para, X)
    # return np.mean((predictions - y) ** 2)
    return -np.corrcoef(predictions, y)[0,1] + 0.2*np.mean((predictions - y) ** 2)

def regress_SR_onsharedmap(shared_map,SR):
    paras=[]
    for head in range(shared_map.shape[0]):
        paras.append([])
        for junc in range(shared_map.shape[1]):
            X = np.array([SR[junc,i,...].ravel() for i in range(SR.shape[1])]).T
            y = shared_map[head,junc].ravel()
            initial_para = [1, 1, 1]
            result = minimize(SR_lossfun, initial_para, args=(X, y))
            paras[-1].append(result.x)
    return np.array(paras)
    

def SRmodel_1(para,X):
    # model 1
    # g: gain for each feature (32); b: discount factor (1); c: bias term (1); sigma: standard deviation (1)
    g = para[:32]
    b,c,sigma = para[32:]
    powers = np.arange(0, X.shape[1])
    return g.reshape(-1,1)*(c+np.sum((b ** powers) * X, axis=1))

def SRmodel_1_predict(para,SR):
    
    X = einops.rearrange(SR,'j s h w->s (j h w)').T
    out = SRmodel_1(para,X)
    out = einops.rearrange(out,'f (j h w)->j h w f',h=32,w=28)
    return out

def SR_lossfun_1(para,SR,w_map, count):

    featind = np.concatenate((np.arange(1,17),np.arange(18,34)))
    
    X = einops.rearrange(SR,'j s h w->s (j h w)').T
    
    # if para[-1]<0:
    #     para[-1]=1e-5
    g = para[:32]
    b,c,sigma = para[32:]
    mu = SRmodel_1(para, X) # feat * (j h w)
    
    weight = count[...,featind]
    J,H,W,F = weight.shape
    weight = einops.rearrange(weight, 'j h w f->f (j h w)')
    
    y = einops.rearrange(w_map[...,featind], 'j h w f->f (j h w)')
    
    LLR = weight * (
        -0.5 * np.log(2 * np.pi)
        - np.log(sigma)
        - ((y - mu)**2) / (2 * sigma**2) )
        
    return LLR.sum()/count.sum()

def lossfun4PSO(para,SR,w_map, count):
    
    featind = np.concatenate((np.arange(1,17),np.arange(18,34)))
    
    X = einops.rearrange(SR,'j s h w->s (j h w)').T

    g = para[:,:32]
    b = para[:,32]
    c = para[:,33]
    # sigma = para[:,34]
    sigma=np.array([1])
    
    powers = np.arange(0, X.shape[1])
    mu = g[:,:,np.newaxis] * (c.reshape(-1,1)+((b.reshape(-1,1) ** powers)[:,np.newaxis,:] * X[np.newaxis,:,:]).sum(-1))[:,np.newaxis,:]
    
    
    weight = count[...,featind]
    J,H,W,F = weight.shape
    weight = einops.rearrange(weight, 'j h w f->f (j h w)')
    
    y = einops.rearrange(w_map[...,featind], 'j h w f->f (j h w)')
    
    LLR = weight[np.newaxis,:,:] * (
        -0.5 * np.log(2 * np.pi)
        - np.log(sigma.reshape(-1,1,1))
        - ((y[np.newaxis,:,:] - mu)**2) / (2 * sigma.reshape(-1,1,1)**2) )
    
    return -LLR.sum(-1).sum(-1)

def fit_SRmodel_1(SR,w_mean,f_count):
    paras=[]
    LLR=[]
    for head in range(w_mean.shape[0]):
        
        # X = np.array([SR[junc,i,...].ravel() for i in range(SR.shape[1])]).T
        # y = shared_map[head,junc].ravel()
        init_g = np.ones(32)
        init_b, init_c, init_sigma = [1],[1],[1]
        # initial_para = np.concatenate((init_g, init_b, init_c, init_sigma))
        initial_para = np.concatenate((init_g, init_b, init_c))
        # result = minimize(SR_lossfun_1, initial_para, args=(SR/SR.sum(-1).sum(-1)[:,0].reshape(-1,1,1,1),w_mean[head],f_count[head]))
        # paras.append(result.x)
        
        # pso approach
        max_bound = np.concatenate((np.ones(32)*1e10, [1, 1e10, 1e10]))
        min_bound = np.concatenate((np.zeros(32), [0, -1e10, 1e-10]))
        bounds = (min_bound[:-1], max_bound[:-1])
        
        # Initialize swarm
        options = {'c1': 0.5, 'c2': 0.3, 'w':0.9,'k':30,'p':2}
        
        # Call instance of PSO with bounds argument
        # optimizer = ps.single.GlobalBestPSO(n_particles=30, dimensions=len(initial_para), options=options, bounds=bounds)
        optimizer = ps.single.LocalBestPSO(n_particles=30, dimensions=len(initial_para), options=options, bounds=bounds)
                
        # Create a partial function with fixed additional arguments
        # loss_function = partial(lossfun4PSO, SR=SR/SR.sum(-1).sum(-1)[:,0].reshape(-1,1,1,1),
        #                         w_map=w_mean[head], 
        #                         count=f_count[head])
        loss_function = partial(lossfun4PSO, SR=SR,
                                w_map=w_mean[head], 
                                count=f_count[head])
        cost, pos = optimizer.optimize(loss_function,iters=1000)
        paras.append(pos)
        LLR.append(-cost)
    return paras,LLR

def lossfun4PSO_2(para,SR,w_map, count):
    
    featind = np.concatenate((np.arange(1,17),np.arange(18,34)))
    
    X = einops.rearrange(SR,'j s h w->s j (h w)').T
    g = para[:,:32]
    b = para[:,32:32+34]
    c = para[:,32+34:32+34+34]
    # sigma = para[:,32+34+34]
    sigma = 1
    
    powers = np.arange(0, X.shape[-1])
    mu = g[:,np.newaxis,np.newaxis,:] * (c[:,np.newaxis,:]+
        ((b[:,np.newaxis,:,np.newaxis]**powers.reshape(1,1,1,-1)) * X[np.newaxis,:,:,:]).sum(-1))[:,:,:,np.newaxis]
    
    
    weight = count[...,featind]
    J,H,W,F = weight.shape
    weight = einops.rearrange(weight, 'j h w f->(h w) j f')
    
    y = einops.rearrange(w_map[...,featind], 'j h w f->(h w) j f')
    
    LLR = weight[np.newaxis,:,:,:] * (
        -0.5 * np.log(2 * np.pi)
        - np.log(sigma.reshape(-1,1,1,1))
        - ((y[np.newaxis,:,:,:] - mu)**2) / (2 * sigma.reshape(-1,1,1,1)**2) )
    
    return -LLR.sum(-1).sum(-1).sum(-1)

def fit_SRmodel_2(SR,w_mean,f_count):
    paras=[]
    LLR=[]
    for head in range(w_mean.shape[0]):
        
        # X = np.array([SR[junc,i,...].ravel() for i in range(SR.shape[1])]).T
        # y = shared_map[head,junc].ravel()
        init_g = np.ones(32)
        init_b = np.ones(34)
        init_c = np.ones(34)
        # init_sigma = [1]
        # initial_para = np.concatenate((init_g, init_b, init_c, init_sigma))
        initial_para = np.concatenate((init_g, init_b, init_c))
        # result = minimize(SR_lossfun_1, initial_para, args=(SR/SR.sum(-1).sum(-1)[:,0].reshape(-1,1,1,1),w_mean[head],f_count[head]))
        # paras.append(result.x)
        
        # pso approach
        max_bound = np.concatenate((np.ones(32)*1e10, np.ones(34), np.ones(34)*1e10, [1e10]))
        min_bound = np.concatenate((np.zeros(32),  np.zeros(34), np.ones(34)*-1e10, [1e-10]))
        bounds = (min_bound[:-1], max_bound[:-1])
        
        # Initialize swarm
        options = {'c1': 0.5, 'c2': 0.3, 'w':0.9,'k':30,'p':2}
        
        # Call instance of PSO with bounds argument
        # optimizer = ps.single.GlobalBestPSO(n_particles=30, dimensions=len(initial_para), options=options, bounds=bounds)
        optimizer = ps.single.LocalBestPSO(n_particles=30, dimensions=len(initial_para), options=options, bounds=bounds)
                
        # Create a partial function with fixed additional arguments
        loss_function = partial(lossfun4PSO, SR=SR/SR.sum(-1).sum(-1)[:,0].reshape(-1,1,1,1),
                                w_map=w_mean[head], 
                                count=f_count[head])
        # loss_function = partial(lossfun4PSO_2, SR=SR,
        #                         w_map=w_mean[head], 
        #                         count=f_count[head])
        cost, pos = optimizer.optimize(loss_function,iters=1000)
        paras.append(pos)
        LLR.append(-cost)
    return paras,LLR



# pytorch models
class SR_models():
    def __init__(self,SR,w_map,count,device='cpu',lr=0.0005, model=1):
        self.SR = torch.Tensor(SR).to(device)
        self.device = device
        featind = np.concatenate((np.arange(1,17),np.arange(18,34)))
        self.sigma=1
        self.w_map = torch.Tensor(w_map[...,featind]).to(device)
        self.count = torch.Tensor(count[...,featind]).to(device)
        # self.powers = torch.Tensor(np.arange(SR.shape[1])).to(device)
        self.powers = torch.Tensor(np.arange(50)).to(device)
        self.model = model
        if model == 1:
            self.SR = self.SR/self.SR.sum(-1).sum(-1)[:,0].view(-1,1,1,1)
            # one gain for each feature, shared discount, bias
            self.g = nn.Parameter(torch.Tensor(np.random.rand(32)).to(device))
            self.b = nn.Parameter(torch.Tensor([1]).to(device))
            self.c = nn.Parameter(torch.Tensor([0]).to(device))
            self.optimizer = optim.AdamW([self.g, self.b, self.c], lr=lr)
        elif model == 2:
            self.SR = self.SR/self.SR.sum(-1).sum(-1).sum(1)[:,0].view(-1,1,1,1,1)
            # one gain for each feature, one discount rate for each direction, shared bias
            self.g = nn.Parameter(torch.Tensor(np.random.rand(32)).to(device))
            self.b = nn.Parameter(torch.Tensor(np.random.rand(4)).to(device))
            self.c = nn.Parameter(torch.Tensor([0]).to(device))
            self.optimizer = optim.AdamW([self.g, self.b, self.c], lr=lr)
        elif model == 3:
            self.SR = self.SR/self.SR.sum(-1).sum(-1).sum(1)[:,0].view(-1,1,1,1,1)
            # one gain for each feature x direction, one discount rate for each direction, shared bias
            self.g = nn.Parameter(torch.Tensor(np.random.rand(4,32)).to(device))
            self.b = nn.Parameter(torch.Tensor(np.random.rand(4)).to(device))
            self.c = nn.Parameter(torch.Tensor([0]).to(device))
            self.optimizer = optim.AdamW([self.g, self.b, self.c], lr=lr)
        elif model == 4:
            self.SR = self.SR/self.SR.sum(-1).sum(-1).sum(1)[:,0].view(-1,1,1,1,1)
            # one gain for each feature x direction, one discount rate for each direction, one bias for each direction
            self.g = nn.Parameter(torch.Tensor(np.random.rand(4,32)).to(device))
            self.b = nn.Parameter(torch.Tensor(np.random.rand(4)).to(device))
            self.c = nn.Parameter(torch.Tensor(np.random.rand(4)).to(device))
            self.optimizer = optim.AdamW([self.g, self.b, self.c], lr=lr)
        elif model == 5:
            self.SR = self.SR/self.SR.sum(-1).sum(-1).sum(1)[:,0].view(-1,1,1,1,1)
            # one gain for each feature x direction, one discount rate for each direction, one bias for each direction
            self.g = nn.Parameter(torch.Tensor(np.random.rand(32)).to(device))
            self.d = nn.Parameter(torch.Tensor(np.random.rand(4)).to(device))
            self.b = nn.Parameter(torch.Tensor(np.random.rand(1)).to(device))
            self.c = nn.Parameter(torch.Tensor(np.random.rand(4)).to(device))
            self.optimizer = optim.AdamW([self.g, self.b, self.c,self.d], lr=lr)
        
    def predict(self):
        if self.model==1:
            discount = self.b ** self.powers
            output = self.g.view(1,1,1,-1)*(self.c+(discount.view(1,-1,1,1) * self.SR)[:,1:,:,:].sum(1)).unsqueeze(-1) # feat, junction, height, width
        elif self.model==2:
            discount = self.b.unsqueeze(-1) ** self.powers.unsqueeze(0)
            output = self.g.view(1,1,1,-1)*(self.c+(discount.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)  * self.SR)[:,:,1:,:,:].sum(2).sum(1)).unsqueeze(-1) 
        elif self.model==3:
            discount = self.b.unsqueeze(-1) ** self.powers.unsqueeze(0)
            output = (self.g.unsqueeze(1).unsqueeze(1).unsqueeze(0)*(self.c+(discount.unsqueeze(0).unsqueeze(-1).unsqueeze(-1) * self.SR)[:,:,1:,:,:].sum(2)).unsqueeze(-1)).sum(1)
        elif self.model==4:
            discount = self.b.unsqueeze(-1) ** self.powers.unsqueeze(0)
            # import ipdb;ipdb.set_trace()
            output = (self.g.unsqueeze(1).unsqueeze(1).unsqueeze(0)*(self.c.view(1,-1,1,1)+(discount.unsqueeze(0).unsqueeze(-1).unsqueeze(-1) * self.SR)[:,:,1:,:,:].sum(2)).unsqueeze(-1)).sum(1)
        elif self.model==5:
            discount = self.b ** self.powers
            # import ipdb;ipdb.set_trace()
            output = (self.d.view(1,-1,1,1,1)*self.g.view(1,1,1,1,-1)*(self.c.view(1,-1,1,1)+(discount.view(1,1,-1,1,1) * self.SR)[:,:,1:,:,:].sum(2)).unsqueeze(-1) )  .sum(1)
        return output
    
    def loss(self,pred):
        # import ipdb;ipdb.set_trace()
        LLR = self.count * (-0.5 * np.log(2 * np.pi) - np.log(self.sigma)
            - ((self.w_map - pred)**2) / (2 * self.sigma**2) )
        return -LLR.sum()
    
    def fit(self,epochs=200,print_every=100):
        for ep in range(epochs):
            pred = self.predict()
            loss = self.loss(pred)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            self.b.data.clamp_min_(0.)
            self.b.data.clamp_max_(1.)
            self.g.data.clamp_min_(0.)
            if ep%print_every==0:
                print(loss)
    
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

class SR_models_flat():
    def __init__(self,SR,w_map,count,device='cpu',lr=0.0005, model=1):
        self.SR = torch.Tensor(SR).to(device)
        self.device = device
        
        if w_map.shape[-1]==34:
            featind = np.concatenate((np.arange(1,16),np.arange(18,33)))
            self.w_map = torch.Tensor(w_map[...,featind]).to(device)
            self.count = torch.Tensor(count[...,featind]).to(device)
        else:
            self.w_map = torch.Tensor(w_map).to(device)
            self.count = torch.Tensor(count).to(device)
        # self.powers = torch.Tensor(np.arange(SR.shape[1])).to(device)
        self.powers = torch.Tensor(np.arange(50)).to(device)
        self.sigma=1
        self.model = model
        n_feats = self.w_map.shape[-1]
        if model == 1:
            self.SR = self.SR/self.SR.sum(-1)[:,0].view(-1,1,1)
            # one gain for each feature, shared discount, bias
            self.g = nn.Parameter(torch.Tensor(np.random.rand(n_feats)).to(device))
            self.b = nn.Parameter(torch.Tensor([1]).to(device))
            self.c = nn.Parameter(torch.Tensor([0]).to(device))
            self.optimizer = optim.AdamW([self.g, self.b, self.c], lr=lr)
        elif model == 2:
            self.SR = self.SR/self.SR.sum(-1).sum(1)[:,0].view(-1,1,1,1)
            # one gain for each feature, one discount rate for each direction, shared bias
            self.g = nn.Parameter(torch.Tensor(np.random.rand(n_feats)).to(device))
            self.b = nn.Parameter(torch.Tensor(np.random.rand(4)).to(device))
            self.c = nn.Parameter(torch.Tensor([0]).to(device))
            self.optimizer = optim.AdamW([self.g, self.b, self.c], lr=lr)
        elif model == 3:
            self.SR = self.SR/self.SR.sum(-1).sum(1)[:,0].view(-1,1,1,1)
            # one gain for each feature x direction, one discount rate for each direction, shared bias
            self.g = nn.Parameter(torch.Tensor(np.random.rand(4,n_feats)).to(device))
            self.b = nn.Parameter(torch.Tensor(np.random.rand(4)).to(device))
            self.c = nn.Parameter(torch.Tensor([0]).to(device))
            self.optimizer = optim.AdamW([self.g, self.b, self.c], lr=lr)
        elif model == 4:
            self.SR = self.SR/self.SR.sum(-1).sum(1)[:,0].view(-1,1,1,1)
            # one gain for each feature x direction, one discount rate for each direction, one bias for each direction
            self.g = nn.Parameter(torch.Tensor(np.random.rand(4,n_feats)).to(device))
            self.b = nn.Parameter(torch.Tensor(np.random.rand(4)).to(device))
            self.c = nn.Parameter(torch.Tensor(np.random.rand(4)).to(device))
            self.optimizer = optim.AdamW([self.g, self.b, self.c], lr=lr)
        elif model == 5:
            self.SR = self.SR/self.SR.sum(-1).sum(1)[:,0].view(-1,1,1,1)
            # one gain for each feature x direction, one discount rate for each direction, one bias for each direction
            self.g = nn.Parameter(torch.Tensor(np.random.rand(n_feats)).to(device))
            self.d = nn.Parameter(torch.Tensor(np.random.rand(4)).to(device))
            self.b = nn.Parameter(torch.Tensor(np.random.rand(1)).to(device))
            self.c = nn.Parameter(torch.Tensor(np.random.rand(4)).to(device))
            self.optimizer = optim.AdamW([self.g, self.b, self.c,self.d], lr=lr)
        elif model == 6:
            self.SR = self.SR/self.SR.sum(-1).sum(1)[:,0].view(-1,1,1,1)
            self.g = nn.Parameter(torch.Tensor(np.random.rand(n_feats)).to(device))
            self.d = nn.Parameter(torch.Tensor(np.random.rand(34,4)).to(device))
            self.b = nn.Parameter(torch.Tensor(np.random.rand(1)).to(device))
            self.c = nn.Parameter(torch.Tensor(np.random.rand(1)).to(device))
            self.optimizer = optim.AdamW([self.g, self.b, self.c,self.d], lr=lr)
        elif model == 7:
            self.SR = self.SR/self.SR.sum(-1).sum(1)[:,0].view(-1,1,1,1)
            self.g = nn.Parameter(torch.Tensor(np.random.rand(n_feats)).to(device))
            self.d = nn.Parameter(torch.Tensor(np.random.rand(4)).to(device))
            self.b = nn.Parameter(torch.Tensor(np.random.rand(1)).to(device))
            self.c = nn.Parameter(torch.Tensor(np.random.rand(1)).to(device))
            self.optimizer = optim.AdamW([self.g, self.b, self.c,self.d], lr=lr)
        
    def predict(self):
        if self.model==1:
            discount = self.b ** self.powers
            output = self.g.view(1,1,-1)*(self.c+(discount.view(1,-1,1) * self.SR)[:,1:,:].sum(1)).unsqueeze(-1) # feat, junction, height, width
        elif self.model==2:
            discount = self.b.unsqueeze(-1) ** self.powers.unsqueeze(0)
            output = self.g.view(1,1,-1)*(self.c+(discount.unsqueeze(0).unsqueeze(-1)  * self.SR)[:,:,1:,:].sum(2).sum(1)).unsqueeze(-1) 
        elif self.model==3:
            discount = self.b.unsqueeze(-1) ** self.powers.unsqueeze(0)
            output = (self.g.unsqueeze(1).unsqueeze(0)*(self.c+(discount.unsqueeze(0).unsqueeze(-1) * self.SR)[:,:,1:,:].sum(2)).unsqueeze(-1)).sum(1)
        elif self.model==4:
            discount = self.b.unsqueeze(-1) ** self.powers.unsqueeze(0)
            # import ipdb;ipdb.set_trace()
            output = (self.g.unsqueeze(1).unsqueeze(0)*(self.c.view(1,-1,1)+(discount.unsqueeze(0).unsqueeze(-1) * self.SR)[:,:,1:,:].sum(2)).unsqueeze(-1)).sum(1)
        elif self.model==5:
            discount = self.b ** self.powers
            # import ipdb;ipdb.set_trace()
            output = (self.d.view(1,-1,1,1)*self.g.view(1,1,1,-1)*(self.c.view(1,-1,1)+(discount.view(1,1,-1,1) * self.SR)[:,:,1:,:].sum(2)).unsqueeze(-1) )  .sum(1)
        elif self.model==6:
            discount = self.b ** self.powers
            # import ipdb;ipdb.set_trace()
            output = (self.d.unsqueeze(-1).unsqueeze(-1)*self.g.view(1,1,1,-1)*(self.c+(discount.view(1,1,-1,1) * self.SR)[:,:,1:,:].sum(2)).unsqueeze(-1) )  .sum(1)
        elif self.model==7:
            discount = self.b ** self.powers
            # import ipdb;ipdb.set_trace()
            output = (self.d.view(1,-1,1,1)*self.g.view(1,1,1,-1)*(self.c+(discount.view(1,1,-1,1) * self.SR)[:,:,1:,:].sum(2)).unsqueeze(-1) )  .sum(1)
        return output
    
    def loss(self,pred):
        # import ipdb;ipdb.set_trace()
        # LLR = self.count * (-0.5 * np.log(2 * np.pi) - np.log(self.sigma)
        #     - ((self.w_map - pred)**2) / (2 * self.sigma**2) )
        # LLR = (-0.5 * np.log(2 * np.pi) - np.log(self.sigma)
        #     - ((self.w_map - pred)**2) / (2 * self.sigma**2) )
        
        LLR = self.count * (-0.5 * np.log(2 * np.pi) - np.log(self.sigma)
            - ((self.w_map - pred)**2) / (2 * self.sigma**2) )/self.count.sum()*self.w_map.numel()
        return -LLR.sum()
    
    def fit(self,epochs=200,print_every=100):
        for ep in range(epochs):
            pred = self.predict()
            loss = self.loss(pred)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            self.b.data.clamp_min_(0.)
            self.b.data.clamp_max_(1.)
            self.g.data.clamp_min_(0.)
            if ep%print_every==0:
                print(loss)

# srm1 = SR_models_flat(ac, w_map,count,lr=1e-2,model=1,device='cuda')   
# srm1 = SR_models_flat(ac_dir, w_map,count,lr=1e-2,model=4,device='cuda')   
# srm1.fit(epochs=100000,print_every=200) 


class dist_models_flat():
    def __init__(self,dist,w_map,count,device='cpu',lr=0.0005, model=1):
        self.dist = torch.Tensor(dist).to(device)
        self.device = device
        if w_map.shape[-1]==34:
            featind = np.concatenate((np.arange(1,16),np.arange(18,33)))
            self.w_map = torch.Tensor(w_map[...,featind]).to(device)
            self.count = torch.Tensor(count[...,featind]).to(device)
        else:
            self.w_map = torch.Tensor(w_map).to(device)
            self.count = torch.Tensor(count).to(device)
        self.model = model
        self.sigma=1
        n_feats = self.w_map.shape[-1]
        if model == 1 or model == 2:
            # self.dist = self.SR/self.SR.sum(-1)[:,0].view(-1,1,1)
            # one gain for each feature, shared discount, bias
            self.g = nn.Parameter(torch.Tensor(np.random.rand(n_feats)).to(device))
            self.b = nn.Parameter(torch.Tensor([1]).to(device))
            self.c = nn.Parameter(torch.Tensor([0]).to(device))
            self.optimizer = optim.AdamW([self.g, self.b, self.c], lr=lr)
        if model==3:
            self.g = nn.Parameter(torch.Tensor(np.random.rand(n_feats)).to(device))
            self.b = nn.Parameter(torch.Tensor([1]).to(device))
            self.c = nn.Parameter(torch.Tensor([0]).to(device))
            self.T = nn.Parameter(torch.Tensor([1]).to(device))
            self.optimizer = optim.AdamW([self.g, self.b, self.c, self.T], lr=lr)
        if model==4:
            self.g = nn.Parameter(torch.Tensor(np.random.rand(n_feats)).to(device))
            self.b = nn.Parameter(torch.Tensor(np.random.rand(34)).to(device))
            self.c = nn.Parameter(torch.Tensor([0]).to(device))
            self.T = nn.Parameter(torch.Tensor([1]).to(device))
            self.optimizer = optim.AdamW([self.g, self.b, self.c, self.T], lr=lr)
        
    def predict(self):
        if self.model==1:
            output = self.g.view(1,1,-1)*(self.c+self.b * self.dist).unsqueeze(-1)
        if self.model==2:
            dist_inv = 1/self.dist
            dist_inv[dist_inv>1]=0
            output = self.g.view(1,1,-1)*(self.c+self.b * dist_inv).unsqueeze(-1)
        if self.model==3:
            output = self.g.view(1,1,-1)*(self.c+self.b * torch.exp(-self.T*self.dist)).unsqueeze(-1)
        if self.model==4:
            # import ipdb;ipdb.set_trace()
            output = self.g.view(1,1,-1)*(self.c+self.b.view(-1,1) * torch.exp(-self.T*self.dist)).unsqueeze(-1)    
        return output
    
    def loss(self,pred):
        # import ipdb;ipdb.set_trace()
        # LLR = self.count * (-0.5 * np.log(2 * np.pi) - np.log(self.sigma)
        #     - ((self.w_map - pred)**2) / (2 * self.sigma**2) )
        # LLR = (-0.5 * np.log(2 * np.pi) - np.log(self.sigma)
        #     - ((self.w_map - pred)**2) / (2 * self.sigma**2) )
        LLR = self.count * (-0.5 * np.log(2 * np.pi) - np.log(self.sigma)
            - ((self.w_map - pred)**2) / (2 * self.sigma**2) )/self.count.sum()*self.w_map.numel()
        return -LLR.sum()
    
    def fit(self,epochs=200,print_every=100):
        for ep in range(epochs):
            pred = self.predict()
            loss = self.loss(pred)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            self.b.data.clamp_min_(0.)
            self.b.data.clamp_max_(1.)
            self.g.data.clamp_min_(0.)
            if ep%print_every==0:
                print(loss)
                
# dist_inv = 1/dist
# dist_inv[dist_inv>1]=0
# distm1 = dist_models_flat(dist_inv, w_map, count)
# distm1.fit(epochs=20000,print_every=1000)


class AttnL2_models_byjunction():
    def __init__(self,features, w_map, count, device='cpu',lr=0.0005, model=1):
        self.feat = torch.Tensor(features).to(device)
        self.device = device
        if w_map.shape[-1]==34:
            featind = np.concatenate((np.arange(1,16),np.arange(18,33)))
            self.w_map = torch.Tensor(w_map[...,featind]).to(device)
            self.count = torch.Tensor(count[...,featind]).to(device)
        else:
            self.w_map = torch.Tensor(w_map).to(device)
            self.count = torch.Tensor(count).to(device)
            
        self.model = model
        self.sigma=torch.Tensor([1]).to(device)
        n_feats = self.w_map.shape[-1]
        
        if model == 1:
            self.powers = torch.Tensor(np.arange(50)).to(device)
            self.SR = self.feat
            self.SR = self.SR/self.SR.sum(-1)[0].view(-1,1)
            # one gain for each feature, shared discount, bias
            self.g = nn.Parameter(torch.Tensor(np.random.rand(n_feats)).to(device))
            self.b = nn.Parameter(torch.Tensor([1]).to(device))
            self.c = nn.Parameter(torch.Tensor([0]).to(device))
            # self.sigma = nn.Parameter(torch.Tensor([1]).to(device))
            self.optimizer = optim.AdamW([self.g, self.b, self.c], lr=lr)
            
            self.bmin=0
            self.bmax=1
            
        if model==2:
            self.powers = torch.Tensor(np.arange(50)).to(device)
            self.SR = self.feat
            self.SR = self.SR/self.SR.sum(-1).sum(1)[0].view(-1,1,1)
            self.g = nn.Parameter(torch.Tensor(np.random.rand(n_feats)).to(device))
            self.d = nn.Parameter(torch.Tensor(np.random.rand(4)).to(device))
            self.b = nn.Parameter(torch.Tensor(np.random.rand(1)).to(device))
            self.c = nn.Parameter(torch.Tensor(np.random.rand(1)).to(device))
            # self.sigma = nn.Parameter(torch.Tensor([1]).to(device))
            self.optimizer = optim.AdamW([self.g, self.b, self.c,self.d], lr=lr)
            
            self.bmin=0
            self.bmax=1
            
        if model==3:
            self.dist = self.feat
            self.g = nn.Parameter(torch.Tensor(np.random.rand(n_feats)).to(device))
            self.b = nn.Parameter(torch.Tensor([1]).to(device))
            self.c = nn.Parameter(torch.Tensor([0]).to(device))
            self.T = nn.Parameter(torch.Tensor([1]).to(device))
            # self.sigma = nn.Parameter(torch.Tensor([1]).to(device))
            self.optimizer = optim.AdamW([self.g, self.b, self.c, self.T,], lr=lr)
            
            self.bmin=0
            self.bmax=1
            
        if model==4:
            self.chunk = self.feat
            self.b = nn.Parameter(torch.Tensor(np.random.rand(self.chunk.shape[0])).to(device))
            self.g = nn.Parameter(torch.Tensor(np.random.rand(n_feats)).to(device))
            # self.sigma = nn.Parameter(torch.Tensor([1]).to(device))
            self.optimizer = optim.AdamW([self.g, self.b,], lr=lr)
            
            self.bmin=-100
            self.bmax=100
        
    def predict(self):
        if self.model==1:
            discount = self.b ** self.powers
            output = self.g.view(1,-1)*(self.c+(discount.view(-1,1) * self.SR)[1:,:].sum(0)).unsqueeze(-1) # feat, junction, height, width
            
        if self.model==2:
            discount = self.b ** self.powers
            # import ipdb;ipdb.set_trace()
            output = (self.d.view(-1,1,1)*self.g.view(1,1,-1)*(self.c+(discount.view(1,-1,1) * self.SR)[:,1:,:].sum(1)).unsqueeze(-1) ).sum(0)
            
        if self.model==3:
            output = self.g.view(1,-1)*(self.c+self.b * torch.exp(-self.T*self.dist)).unsqueeze(-1)
            
        if self.model==4:
            # import ipdb;ipdb.set_trace()
            output = self.g.view(1,-1)*(self.b.view(-1,1) * self.chunk).sum(0).unsqueeze(-1)    
        return output
    
    def loss(self,pred):
        # import ipdb;ipdb.set_trace()
        # LLR = self.count * (-0.5 * np.log(2 * np.pi) - np.log(self.sigma)
        #     - ((self.w_map - pred)**2) / (2 * self.sigma**2) )
        # LLR = (-0.5 * np.log(2 * np.pi) - np.log(self.sigma)
        #     - ((self.w_map - pred)**2) / (2 * self.sigma**2) )
        # LLR = self.count * (-0.5 * np.log(2 * np.pi) - torch.log(self.sigma)
        #     - ((self.w_map - pred)**2) / (2 * self.sigma**2) )/self.count.sum()*self.w_map.numel(
        #     ) - F.cosine_similarity(pred.T, self.w_map.T)
        
        # return -LLR.sum()
        loss  = self.count * (self.w_map - pred)**2 /self.count.sum()*self.w_map.numel()
        return loss.sum()
    
    def llr(self):
        pred = self.predict()
        # LLR = self.count * (-0.5 * np.log(2 * np.pi) - np.log(self.sigma)
        #     - ((self.w_map - pred)**2) / (2 * self.sigma**2) )/self.count.sum()*self.w_map.numel()
        LLR = (-0.5 * np.log(2 * np.pi) - torch.log(self.sigma)
            - ((self.w_map - pred)**2) / (2 * self.sigma**2) )
        return LLR.sum()
    
    def fit(self,epochs=200,print_every=100):
        for ep in range(epochs):
            pred = self.predict()
            loss = self.loss(pred)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            self.b.data.clamp_min_(self.bmin)
            self.b.data.clamp_max_(self.bmax)
            self.g.data.clamp_min_(0.)
            if ep%print_every==0:
                print(f'loss = {deformat(loss)}, llr = {deformat(self.llr())}')
                
# m1 = AttnL2_models_byjunction(ac[0],w_map[0],count[0],device='cuda',model=1)
# m1 = AttnL2_models_byjunction(ac_dir[0],w_map[0],count[0],device='cuda',model=2)
# m1 = AttnL2_models_byjunction(mdist[0],w_map[0],count[0],device='cuda',model=3)
# m1 = AttnL2_models_byjunction(pcs,w_map[0],count[0],device='cuda',model=4)
# m1.fit(epochs=20000,print_every=5000)



class full_models_byjunction():
    def __init__(self,SR, dist, chunk, w_map, count, device='cpu',lr=0.0005, model=1):
        self.SR = torch.Tensor(SR).to(device)
        self.dist = torch.Tensor(dist).to(device)
        self.chunk = torch.Tensor(chunk).to(device)
        self.device = device
        if w_map.shape[-1]==34:
            featind = np.concatenate((np.arange(1,16),np.arange(18,33)))
            self.w_map = torch.Tensor(w_map[...,featind]).to(device)
            self.count = torch.Tensor(count[...,featind]).to(device)
        else:
            self.w_map = torch.Tensor(w_map).to(device)
            self.count = torch.Tensor(count).to(device)
            
        self.model = model
        self.sigma=torch.Tensor([1]).to(device)
        n_feats = self.w_map.shape[-1]
        
        if model == 1:
            self.powers = torch.Tensor(np.arange(50)).to(device)
            self.SR = self.SR/self.SR.sum(-1)[0].view(-1,1)
            # one gain for each feature, shared discount, bias
            self.g = nn.Parameter(torch.Tensor(np.random.rand(n_feats)).to(device))
            
            self.d = nn.Parameter(torch.Tensor(np.random.rand(4)).to(device))
            self.gamma = nn.Parameter(torch.Tensor(np.random.rand(1)).to(device))
            self.bias = nn.Parameter(torch.Tensor(np.random.rand(1)).to(device))
            
            self.b = nn.Parameter(torch.Tensor([1]).to(device))
            self.T = nn.Parameter(torch.Tensor([1]).to(device))
            
            self.w = nn.Parameter(torch.Tensor(np.random.rand(self.chunk.shape[0])).to(device))
            
            
            self.optimizer = optim.AdamW([self.g, self.d, self.gamma, self.b, self.T, self.bias, self.w], lr=lr)
            
            self.bmin=0
            self.bmax=1
            
    def predict(self):

        if self.model==1:
            discount = self.b ** self.powers
            # import ipdb;ipdb.set_trace()
            output =  ((self.d.view(-1,1)*((discount.view(1,-1,1) * self.SR)[:,1:,:].sum(1))).sum(0) + self.b * torch.exp(-self.T*self.dist) + (self.w.view(-1,1) * self.chunk).sum(0)
                       + self.bias).unsqueeze(-1) * self.g.view(1,-1)

        return output
    
    def loss(self,pred):
        # import ipdb;ipdb.set_trace()
        # LLR = self.count * (-0.5 * np.log(2 * np.pi) - np.log(self.sigma)
        #     - ((self.w_map - pred)**2) / (2 * self.sigma**2) )
        # LLR = (-0.5 * np.log(2 * np.pi) - np.log(self.sigma)
        #     - ((self.w_map - pred)**2) / (2 * self.sigma**2) )
        # LLR = self.count * (-0.5 * np.log(2 * np.pi) - torch.log(self.sigma)
        #     - ((self.w_map - pred)**2) / (2 * self.sigma**2) )/self.count.sum()*self.w_map.numel(
        #     ) - F.cosine_similarity(pred.T, self.w_map.T)
        
        # return -LLR.sum()
        loss  = self.count * (self.w_map - pred)**2 /self.count.sum()*self.w_map.numel()
        return loss.sum()
    
    def llr(self):
        pred = self.predict()
        # LLR = self.count * (-0.5 * np.log(2 * np.pi) - np.log(self.sigma)
        #     - ((self.w_map - pred)**2) / (2 * self.sigma**2) )/self.count.sum()*self.w_map.numel()
        LLR = (-0.5 * np.log(2 * np.pi) - torch.log(self.sigma)
            - ((self.w_map - pred)**2) / (2 * self.sigma**2) )
        return LLR.sum()
    
    def fit(self,epochs=200,print_every=100):
        for ep in range(epochs):
            pred = self.predict()
            loss = self.loss(pred)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # self.b.data.clamp_min_(self.bmin)
            # self.b.data.clamp_max_(self.bmax)
            # self.g.data.clamp_min_(0.)
            if ep%print_every==0:
                print(f'loss = {deformat(loss)}, llr = {deformat(self.llr())}')
                
# In[] 
class featuremixer(nn.Module):
    def __init__(self,input_size=2,layers=4,hidden_size=32,output_size=1):
        super().__init__()
        layer = []
        if layers>0:
            for i in range(layers+1):
                if i == 0:
                    inps = input_size
                else:
                    inps = hidden_size
                if i==layers:
                    outs = output_size
                    layer.append(nn.ModuleList([nn.Linear(inps, outs)]))
                else:
                    outs = hidden_size
                    layer.append(nn.ModuleList([nn.Linear(inps, outs),nn.ReLU()]))
        else:
            layer.append(nn.ModuleList([nn.Linear(input_size, output_size)]))
        self.layers = nn.ModuleList(layer)
        self.lossfun = nn.MSELoss()
    
        self.initialize_weights()

    def initialize_weights(self):
        for lyr in self.layers:
            nn.init.xavier_uniform_(lyr[0].weight)

    def forward(self,x,y):
        for lyr in self.layers:
            for m in lyr:
                x = m(x)
        loss = self.lossfun(x,y)
        # loss = torch.mean(((x-y)/y)**2)
        return x,loss
    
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
        

def getchunks(subject='omega',method='nmf_with_dir',n_cp=32,seqlength=100, walkable=None):
    if method=='nmf' or 'pca':
        if subject=='omega':
            with open('F:\\pacman results\\eye prediction paper figures\\PacmanPosSequence_omega.pkl','rb') as f:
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
        if subject=='omega':
            with open('F:\\pacman results\\eye prediction paper figures\\PacmanPosSequence_detron.pkl','rb') as f:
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
                
        if subject=='agent':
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

def getturncounts(s_, walkable):
    pac_tile = walkable.copy()
    pac_tile[13:17,13:15] = 0
    # ave_graph, aves, adjmat = generate_avegraph(walkable)
    junc_labels,junctions = assign_junction_labels(s_)
    juncs = np.flipud(np.array(junctions)).T
    yt,xt = np.where(pac_tile==1)
    
    turn_counts=[]
    for j,junc in enumerate(juncs):
        junc_turn_counts=[]
        for d in range(4):
            if d == 0:
                move = np.array([0,-1])
            elif d == 1:
                move = np.array([-1,0])
            elif d == 2:
                move = np.array([1,0])
            elif d == 3:
                move = np.array([0,1])
            pac = junc + move
            if pac_tile[pac[1],pac[0]]!=1:
                continue
            ave_graph, aves, adjmat = generate_avegraph(walkable, splitat=tuple(pac))
            
            tmp = np.zeros(walkable.shape)
            i_ave = np.where([(tuple(pac) in node)&(tuple(junc) in node) for node in aves])[0].item()
            for t, xy in enumerate(zip(xt,yt)):
                i_ave2 = np.where([xy in node for node in aves])[0]
                tmp[xy[1],xy[0]] = np.min([nx.shortest_path_length(ave_graph, source=i_ave, target=ia2) for ia2 in i_ave2])
            tmp[13:17,13:15] = tmp[12,15]
            junc_turn_counts.append(tmp[walkable==1])
        turn_counts.append(np.array(junc_turn_counts))

    return turn_counts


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
        
def getchunks(subject='omega',method='nmf_with_dir',n_cp=32,seqlength=100, walkable=None):
    if method=='nmf' or 'pca':
        if subject=='omega':
            with open('F:\\pacman results\\eye prediction paper figures\\PacmanPosSequence_omega.pkl','rb') as f:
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
        
        if subject=='detron':
            with open('F:\\pacman results\\eye prediction paper figures\\PacmanPosSequence_detron.pkl','rb') as f:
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
        
        if subject=='agent':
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



def generate_avegraph(walkable, splitat=None):
    aves = []
    for r, row in enumerate(walkable):
        tmp=[]
        for c, t in enumerate(row):
            if t==1:
                tmp.append((c,r))
            if t==0 or ((splitat is not None) and ((c,r)==splitat)):
                if len(tmp)>1:
                    if ~np.any([x in tmp for x in [(13,13),(14,13),(13,14),(14,14),(13,15),(14,15),(13,16),(14,16)]]):
                        if tmp[0][0]==0:
                            for c_rev, t_rev in enumerate(np.flip(row)):
                                if t_rev==1:
                                    tmp.append((len(row)-1-c_rev,r))
                                if t_rev==0 or ((splitat is not None) and ((len(row)-1-c_rev,r)==splitat)):
                                    break
                        aves.append(tmp)
                if t==0:
                    tmp=[]
                else:
                    tmp = [(c,r)]
                
    # del aves[8],aves[8],aves[9],aves[9]
    
    for c, column in enumerate(walkable.T):
        tmp=[]
        for r, t in enumerate(column):
            if t==1:
                tmp.append((c,r))
            if t==0 or ((splitat is not None) and ((c,r)==splitat)):
                if len(tmp)>1:
                    if ~np.any([x in tmp for x in [(13,13),(14,13),(13,14),(14,14),(13,15),(14,15),(13,16),(14,16)]]):
                        aves.append(tmp)
                if t==0:
                    tmp=[]
                else:
                    tmp = [(c,r)]
    # del aves[28],aves[28]
    
    adjmat = np.zeros((len(aves),len(aves)))
    for i, node in enumerate(aves):
        for j, n2 in enumerate(aves):
            if len(set(node).intersection(set(n2)))==1:
                adjmat[i,j] = adjmat[j,i] = 1
    
    ave_graph = nx.from_numpy_array(adjmat)
    nx.set_node_attributes(ave_graph, aves, "name")
    return ave_graph, aves, adjmat



def pc_recon(pcs, attn_weight_maps, configs, AttnMazeComp,walkable=None, intercept=True):

    lnm_weights = []
    recon_attnWM = []
    lnm_weights_sp = []
    recon_AMC = []
    for j in tqdm(range(34)):
        lnmweightmat = np.zeros((attn_weight_maps[j].shape[0],2,30,pcs.shape[0]+intercept*1))   
        lnmweightmat_sp = np.zeros((AttnMazeComp[j].shape[0],2,pcs.shape[0]+intercept*1))
        Rawm = np.zeros(attn_weight_maps[j].shape)
        Ramc = np.zeros(AttnMazeComp[j].shape)
        for ith_dir in range(attn_weight_maps[j].shape[0]):   
            for head in range(2):
                mc_304 = attn_reshape(AttnMazeComp[j][ith_dir,head],configs)[2:34][walkable==1]
                lr = LinearRegression(fit_intercept=intercept)
                lr.fit(pcs.T,mc_304)
                lnmweightmat_sp[ith_dir,head,:len(lr.coef_)] = lr.coef_
                if intercept: 
                    lnmweightmat_sp[ith_dir,head,-1] = lr.intercept_
                
                pred = walkable2map(lr.predict(pcs.T), walkable,fill=np.nan)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    tmp = np.nanmean(einops.rearrange(pred,'(nh h) (nw w)->(nh nw) (h w)',h=2,w=2),axis=-1)
                tmp[tmp!=tmp]=-15
                Ramc[ith_dir,head,:] = tmp
                
                wm_304 = attn_weight_maps[j][ith_dir,head,...]
                for feat in range(30):
                    lr = LinearRegression(fit_intercept=intercept)
                    lr.fit(pcs.T,wm_304[:,feat])
                    lnmweightmat[ith_dir,head,feat,:len(lr.coef_)] = lr.coef_
                    if intercept: 
                        lnmweightmat[ith_dir,head,feat,-1] = lr.intercept_
                    Rawm[ith_dir,head,:,feat] = lr.predict(pcs.T)
                    
        lnm_weights.append(lnmweightmat)
        recon_attnWM.append(Rawm)
        lnm_weights_sp.append(lnmweightmat_sp)
        recon_AMC.append(Ramc)
    return lnm_weights, recon_attnWM, lnm_weights_sp, recon_AMC

def bilinear_solver(wm_304,intercept=True):
    X = np.random.randn(wm_304.shape[0],1)
    er=[]
    lr = LinearRegression(fit_intercept=intercept)
    for itr in range(100):
        a=[]
        b0=[]
        for feat in range(30):
            lr.fit(X,wm_304[:,feat])
            a.append(lr.coef_)
            if intercept is True:
                b0.append(lr.intercept_)
            else:
                b0.append(0)
        a = np.array(a)
        b0=np.array(b0)
        X =(wm_304-b0.reshape(1,-1))@a / (a.T@a).item()
        er.append(((X@a.T+b0.reshape(1,-1)-wm_304)**2).sum())
        
    return X,a,b0

def pc_recon_sharedmap(pcs, attn_weight_maps, configs, AttnMazeComp,walkable=None, intercept=True):

    lnm_weights = []
    recon_attnWM = []
    lnm_weights_sp = []
    recon_AMC = []
    for j in tqdm(range(34)):
        lnmweightmat = np.zeros((attn_weight_maps[j].shape[0],2,pcs.shape[0]+intercept*1))   
        lnmweightmat_sp = np.zeros((AttnMazeComp[j].shape[0],2,pcs.shape[0]+intercept*1))
        Rawm = np.zeros(attn_weight_maps[j].shape)
        Ramc = np.zeros(AttnMazeComp[j].shape)
        for ith_dir in range(attn_weight_maps[j].shape[0]):   
            for head in range(2):
                mc_304 = attn_reshape(AttnMazeComp[j][ith_dir,head],configs)[2:34][walkable==1]
                lr = LinearRegression(fit_intercept=intercept)
                lr.fit(pcs.T,mc_304)
                lnmweightmat_sp[ith_dir,head,:len(lr.coef_)] = lr.coef_
                if intercept: 
                    lnmweightmat_sp[ith_dir,head,-1] = lr.intercept_
                
                pred = walkable2map(lr.predict(pcs.T), walkable,fill=np.nan)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    tmp = np.nanmean(einops.rearrange(pred,'(nh h) (nw w)->(nh nw) (h w)',h=2,w=2),axis=-1)
                tmp[tmp!=tmp]=-15
                Ramc[ith_dir,head,:] = tmp
                
                wm_304 = attn_weight_maps[j][ith_dir,head,...]
                
                
                latent_map, map_w,map_b = bilinear_solver(wm_304)
                
                lr = LinearRegression(fit_intercept=intercept)
                lr.fit(pcs.T,latent_map.squeeze())
                lnmweightmat[ith_dir,head,:len(lr.coef_)] = lr.coef_
                pred_map = lr.predict(pcs.T)
                if intercept: 
                    lnmweightmat[ith_dir,head,-1] = lr.intercept_
                for feat in range(30):
                    Rawm[ith_dir,head,:,feat] = pred_map*map_w[feat]+map_b[feat]
                    
        lnm_weights.append(lnmweightmat)
        recon_attnWM.append(Rawm)
        lnm_weights_sp.append(lnmweightmat_sp)
        recon_AMC.append(Ramc)
    return lnm_weights, recon_attnWM, lnm_weights_sp, recon_AMC


def dist_recon_sharedmap(dist, attn_weight_maps, configs, AttnMazeComp,walkable=None,):
   
    lnm_weights = []
    recon_attnWM = []
    lnm_weights_sp = []
    recon_AMC = []
    for j in tqdm(range(34)):
        d = dist[j]
        if len(d.shape)==1:
            d = d.reshape(-1,1)
        lnmweightmat = np.zeros((attn_weight_maps[j].shape[0],2,d.shape[1]+1))   
        lnmweightmat_sp = np.zeros((AttnMazeComp[j].shape[0],2,d.shape[1]+1))
        Rawm = np.zeros(attn_weight_maps[j].shape)
        Ramc = np.zeros(AttnMazeComp[j].shape)
        for ith_dir in range(attn_weight_maps[j].shape[0]):   
            for head in range(2):
                mc_304 = attn_reshape(AttnMazeComp[j][ith_dir,head],configs)[2:34][walkable==1]
                lr = LinearRegression()
                lr.fit(d,mc_304)
                lnmweightmat_sp[ith_dir,head,:-1] = lr.coef_
                lnmweightmat_sp[ith_dir,head,-1] = lr.intercept_
                
                pred = walkable2map(lr.predict(d), walkable,fill=np.nan)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    tmp = np.nanmean(einops.rearrange(pred,'(nh h) (nw w)->(nh nw) (h w)',h=2,w=2),axis=-1)
                tmp[tmp!=tmp]=-15
                Ramc[ith_dir,head,:] = tmp
                
                wm_304 = attn_weight_maps[j][ith_dir,head,...]
                
                latent_map, map_w,map_b = bilinear_solver(wm_304)
                
                lr = LinearRegression()
                lr.fit(d, latent_map.squeeze())
                lnmweightmat[ith_dir,head,:-1] = lr.coef_
                lnmweightmat[ith_dir,head,-1] = lr.intercept_
                pred_map = lr.predict(d)

                for feat in range(30):
                    Rawm[ith_dir,head,:,feat] = pred_map*map_w[feat]+map_b[feat]

                    
        lnm_weights.append(lnmweightmat)
        recon_attnWM.append(Rawm)
        lnm_weights_sp.append(lnmweightmat_sp)
        recon_AMC.append(Ramc)
    return lnm_weights, recon_attnWM, lnm_weights_sp, recon_AMC


def dist_recon(dist, attn_weight_maps, configs, AttnMazeComp,walkable=None,):
   
    lnm_weights = []
    recon_attnWM = []
    lnm_weights_sp = []
    recon_AMC = []
    for j in tqdm(range(34)):
        d = dist[j]
        if len(d.shape)==1:
            d = d.reshape(-1,1)
        lnmweightmat = np.zeros((attn_weight_maps[j].shape[0],2,30,d.shape[1]+1))   
        lnmweightmat_sp = np.zeros((AttnMazeComp[j].shape[0],2,d.shape[1]+1))
        Rawm = np.zeros(attn_weight_maps[j].shape)
        Ramc = np.zeros(AttnMazeComp[j].shape)
        for ith_dir in range(attn_weight_maps[j].shape[0]):   
            for head in range(2):
                mc_304 = attn_reshape(AttnMazeComp[j][ith_dir,head],configs)[2:34][walkable==1]
                lr = LinearRegression()
                lr.fit(d,mc_304)
                lnmweightmat_sp[ith_dir,head,:-1] = lr.coef_
                lnmweightmat_sp[ith_dir,head,-1] = lr.intercept_
                
                pred = walkable2map(lr.predict(d), walkable,fill=np.nan)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    tmp = np.nanmean(einops.rearrange(pred,'(nh h) (nw w)->(nh nw) (h w)',h=2,w=2),axis=-1)
                tmp[tmp!=tmp]=-15
                Ramc[ith_dir,head,:] = tmp
                
                wm_304 = attn_weight_maps[j][ith_dir,head,...]
                for feat in range(30):
                    lr = LinearRegression()
                    lr.fit(d,wm_304[:,feat])
                    lnmweightmat[ith_dir,head,feat,:-1] = lr.coef_
                    lnmweightmat[ith_dir,head,feat,-1] = lr.intercept_
                    Rawm[ith_dir,head,:,feat] = lr.predict(d)
                    
        lnm_weights.append(lnmweightmat)
        recon_attnWM.append(Rawm)
        lnm_weights_sp.append(lnmweightmat_sp)
        recon_AMC.append(Ramc)
    return lnm_weights, recon_attnWM, lnm_weights_sp, recon_AMC

def turn_recon(turn_counts, attn_weight_maps, configs, AttnMazeComp,walkable=None,):
    lnm_weights = []
    recon_attnWM = []
    lnm_weights_sp = []
    recon_AMC = []
    
    d = turn_counts[0][0]
    if len(d.shape)==1:
        d = d.reshape(-1,1)
        
    for j in tqdm(range(34)):
       
        lnmweightmat = np.zeros((attn_weight_maps[j].shape[0],2,30,d.shape[-1]+1))   
        lnmweightmat_sp = np.zeros((AttnMazeComp[j].shape[0],2,d.shape[-1]+1))
        Rawm = np.zeros(attn_weight_maps[j].shape)
        Ramc = np.zeros(AttnMazeComp[j].shape)
        for ith_dir in range(attn_weight_maps[j].shape[0]):   
            d = turn_counts[j][ith_dir]
            if len(d.shape)==1:
                d = d.reshape(-1,1)
            for head in range(2):
                mc_304 = attn_reshape(AttnMazeComp[j][ith_dir,head],configs)[2:34][walkable==1]
                lr = LinearRegression()
                lr.fit(d,mc_304)
                lnmweightmat_sp[ith_dir,head,:-1] = lr.coef_
                lnmweightmat_sp[ith_dir,head,-1] = lr.intercept_
                
                pred = walkable2map(lr.predict(d), walkable,fill=np.nan)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    tmp = np.nanmean(einops.rearrange(pred,'(nh h) (nw w)->(nh nw) (h w)',h=2,w=2),axis=-1)
                tmp[tmp!=tmp]=-15
                Ramc[ith_dir,head,:] = tmp
                
                wm_304 = attn_weight_maps[j][ith_dir,head,...]
                for feat in range(30):
                    lr = LinearRegression()
                    lr.fit(d, wm_304[:,feat])
                    lnmweightmat[ith_dir,head,feat,:-1] = lr.coef_
                    lnmweightmat[ith_dir,head,feat,-1] = lr.intercept_
                    Rawm[ith_dir,head,:,feat] = lr.predict(d)
                    
        lnm_weights.append(lnmweightmat)
        recon_attnWM.append(Rawm)
        lnm_weights_sp.append(lnmweightmat_sp)
        recon_AMC.append(Ramc)
    return lnm_weights, recon_attnWM, lnm_weights_sp, recon_AMC

def SR_recon(access_counts, attn_weight_maps, configs,AttnMazeComp, extra_feats=None,walkable=None,):
   
    lnm_weights = []
    recon_attnWM = []
    lnm_weights_sp = []
    recon_AMC = []
    
        
    for j in tqdm(range(34)):
       
        # lnmweightmat = np.zeros((attn_weight_maps[j].shape[0],2,30,d.shape[-1]+1))   
        # lnmweightmat_sp = np.zeros((AttnMazeComp[j].shape[0],2,d.shape[-1]+1))
        Rawm = np.zeros(attn_weight_maps[j].shape)
        Ramc = np.zeros(AttnMazeComp[j].shape)
        for ith_dir in range(attn_weight_maps[j].shape[0]):   
            
            if extra_feats is not None:
                d = extra_feats[j][ith_dir]
                if len(d.shape)==1:
                    d = d.reshape(-1,1)
            else:
                d=None
            
            for head in range(2):
                mc_304 = attn_reshape(AttnMazeComp[j][ith_dir,head],configs)[2:34][walkable==1]
                sm1 = SR_model(access_counts[j][ith_dir:ith_dir+1], mc_304, extra_feats=d)
                sm1.fit(epochs=10000,print_every=10000)
                
                pred = walkable2map(deformat(sm1.predict()), walkable,fill=np.nan)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    tmp = np.nanmean(einops.rearrange(pred,'(nh h) (nw w)->(nh nw) (h w)',h=2,w=2),axis=-1)
                tmp[tmp!=tmp]=-15
                Ramc[ith_dir,head,:] = tmp
                
                wm_304 = attn_weight_maps[j][ith_dir,head,...]
                for feat in range(30):
                    sm1 = SR_model(access_counts[j][ith_dir:ith_dir+1], wm_304[:,feat], extra_feats=d)
                    sm1.fit(epochs=10000,print_every=10000)
                    # lnmweightmat[ith_dir,head,feat,:-1] = lr.coef_
                    # lnmweightmat[ith_dir,head,feat,-1] = lr.intercept_
                    Rawm[ith_dir,head,:,feat] = deformat(sm1.predict())
                    
        # lnm_weights.append(lnmweightmat)
        recon_attnWM.append(Rawm)
        # lnm_weights_sp.append(lnmweightmat_sp)
        recon_AMC.append(Ramc)
    return recon_attnWM, recon_AMC

def multiSR_recon(access_counts, attn_weight_maps, AttnMazeComp, extra_feats=None):
   
    lnm_weights = []
    recon_attnWM = []
    lnm_weights_sp = []
    recon_AMC = []
    
        
    for j in tqdm(range(34)):
       
        # lnmweightmat = np.zeros((attn_weight_maps[j].shape[0],2,30,d.shape[-1]+1))   
        # lnmweightmat_sp = np.zeros((AttnMazeComp[j].shape[0],2,d.shape[-1]+1))
        Rawm = np.zeros(attn_weight_maps[j].shape)
        Ramc = np.zeros(AttnMazeComp[j].shape)
        for ith_dir in range(attn_weight_maps[j].shape[0]):   
            
            if extra_feats is not None:
                d = extra_feats[j][ith_dir]
                if len(d.shape)==1:
                    d = d.reshape(-1,1)
            else:
                d=None
            
            for head in range(2):
                mc_304 = attn_reshape(AttnMazeComp[j][ith_dir,head],configs)[2:34][walkable==1]
                sm1 = SR_model(access_counts[j], mc_304, extra_feats=d)
                sm1.fit(epochs=10000,print_every=10000)
                
                pred = walkable2map(deformat(sm1.predict()), walkable,fill=np.nan)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    tmp = np.nanmean(einops.rearrange(pred,'(nh h) (nw w)->(nh nw) (h w)',h=2,w=2),axis=-1)
                tmp[tmp!=tmp]=-15
                Ramc[ith_dir,head,:] = tmp
                
                wm_304 = attn_weight_maps[j][ith_dir,head,...]
                for feat in range(30):
                    sm1 = SR_model(access_counts[j], wm_304[:,feat], extra_feats=d)
                    sm1.fit(epochs=10000,print_every=10000)
                    # lnmweightmat[ith_dir,head,feat,:-1] = lr.coef_
                    # lnmweightmat[ith_dir,head,feat,-1] = lr.intercept_
                    Rawm[ith_dir,head,:,feat] = deformat(sm1.predict())
                    
        # lnm_weights.append(lnmweightmat)
        recon_attnWM.append(Rawm)
        # lnm_weights_sp.append(lnmweightmat_sp)
        recon_AMC.append(Ramc)
    return recon_attnWM, recon_AMC

def multiSR_recon_sharedmap(access_counts, attn_weight_maps, configs, AttnMazeComp, extra_feats=None, walkable=None):
   
    lnm_weights = []
    recon_attnWM = []
    lnm_weights_sp = []
    recon_AMC = []
    
        
    for j in tqdm(range(34)):
        Rawm = np.zeros(attn_weight_maps[j].shape)
        Ramc = np.zeros(AttnMazeComp[j].shape)
        for ith_dir in range(attn_weight_maps[j].shape[0]):   
            
            if extra_feats is not None:
                d = extra_feats[j][ith_dir]
                if len(d.shape)==1:
                    d = d.reshape(-1,1)
            else:
                d=None
            
            for head in range(2):
                mc_304 = attn_reshape(AttnMazeComp[j][ith_dir,head],configs)[2:34][walkable==1]
                sm1 = SR_model(access_counts[j], mc_304, extra_feats=d)
                sm1.fit(epochs=10000,print_every=10000)
                
                pred = walkable2map(deformat(sm1.predict()), walkable,fill=np.nan)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    tmp = np.nanmean(einops.rearrange(pred,'(nh h) (nw w)->(nh nw) (h w)',h=2,w=2),axis=-1)
                tmp[tmp!=tmp]=-15
                Ramc[ith_dir,head,:] = tmp
                
                wm_304 = attn_weight_maps[j][ith_dir,head,...]
                latent_map, map_w,map_b = bilinear_solver(wm_304)
                
                sm1 = SR_model(access_counts[j], latent_map.squeeze(), extra_feats=d)
                sm1.fit(epochs=10000,print_every=10000)
                pred_map = deformat(sm1.predict())
                
                for feat in range(30):
                    Rawm[ith_dir,head,:,feat] = pred_map*map_w[feat]+map_b[feat]
                    
        # lnm_weights.append(lnmweightmat)
        recon_attnWM.append(Rawm)
        # lnm_weights_sp.append(lnmweightmat_sp)
        recon_AMC.append(Ramc)
    return recon_attnWM, recon_AMC


                    

# def recon_accuracy(recon_attnWM, recon_AMC, fms, s_,a_, model, configs, i_model=22, walkable=None,monkey='omega'):
    
#     obj_ind = np.concatenate((range(1,16),range(18,33)))
#     feat_ind = np.concatenate((range(1,17),range(18,34)))

#     # dataname = 'real_gamestate_desp_unnormattn_olobj_omega20241113'
#     # dataname = 'real_gamestate_desp_unnormattn_olobj_omega20241206_mean4tiles'
#     with open(f'F:\\pacman results\\eye prediction paper figures\\dspmeanattn_{monkey}_test.pkl','rb') as f:
#         s_gen,p_attn_ori, p_attn_samples, o_attn_samples = pickle.load(f)

#     p_min = np.array([x.min(0) for x in p_attn_samples]).min(0)
#     p_max = np.array([x.max(0) for x in p_attn_samples]).max(0)
#     o_min = np.array([[x[:,0,:,:].min(),x[:,1,:,:].min()] for x in o_attn_samples]).min(0)
#     o_max = np.array([[x[:,0,:,:].max(),x[:,1,:,:].max()] for x in o_attn_samples]).max(0)

#     rcst_corr = []
#     for i in tqdm(range(s_.shape[0])):
#         gt_attn = get_attns(model,s_[i:i+1],a_[0:1],softmax=False)
#         gt_l2attn = gt_attn[1][0,:,0,1:]
        
#         w = np.stack((fms[i_model][0][0],fms[i_model][1][0])).squeeze() #[model][head][weight/bias]
#         bias = np.stack((fms[i_model][0][1],fms[i_model][1][1])).squeeze() 
#         j, ith_dir = find_dir(deformat(s_[i]), walkable)

#         wm = np.array([np.stack([walkable2map(recon_attnWM[j][ith_dir][h,:,i],walkable) for i in range(30)],axis=-1) for h in range(2)])
#         objattn = (deformat(s_[i])[np.newaxis,...,obj_ind]*wm -o_min.reshape(-1,1,1,1))/(o_max.reshape(-1,1,1,1)-o_min.reshape(-1,1,1,1))
#         mc = (recon_AMC[j][ith_dir, :, :]-o_min.reshape(-1,1))/(o_max.reshape(-1,1)-o_min.reshape(-1,1))
#         recon_attn = einops.rearrange( (einops.rearrange(objattn,'head (nh h) (nw w) feat -> head nh nw feat (h w)', h=2,w=2).mean(-1)
#                       *w[:,np.newaxis,np.newaxis,:30]).sum(-1), 'h nh nw->h (nh nw)') + mc*w[:,30:] + bias.reshape(-1,1)
#         recon_attn = recon_attn*(p_max.reshape(-1,1)-p_min.reshape(-1,1))+p_min.reshape(-1,1)
        
#         non_emp_t = np.fliplr(np.array(np.where(deformat(s_[i])[...,feat_ind].sum(-1)>0)).T)
#         # import ipdb;ipdb.set_trace()
#         non_emp_p = np.array([coor2tokind(pos) for pos in non_emp_t])
        
#         rcst_corr.append(np.array([stats.spearmanr(recon_attn[0,non_emp_p-1],gt_l2attn[0,non_emp_p-1]).statistic,
#                                    stats.spearmanr(recon_attn[1,non_emp_p-1],gt_l2attn[1,non_emp_p-1]).statistic]))
#     rcst_corr = np.array(rcst_corr)

#     return rcst_corr

def recon_accuracy(recon_attnWM, recon_AMC, fms, s_,a_, model, configs, i_model=22, walkable=None,monkey='omega', return_results=False,l2attn_recon=None):
    if l2attn_recon is None:
        l2attn_recon = recon_l2attn(recon_attnWM, recon_AMC, fms, s_,a_, i_model=i_model,monkey=monkey,walkable=walkable, softmax=True)
    gt_attn = get_allattn(model, s_, a_,softmax=False)
    rcst_corr=[]
    nep=[]
    wlp=[]
    obj_ind = np.concatenate((range(1,16),range(18,33)))
    feat_ind = np.concatenate((range(1,17),range(18,34)))
    for i in tqdm(range(s_.shape[0])):        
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


def recon_attn_old(recon_attnWM, recon_AMC, fms, s_,a_, model, configs, l1attnW, i_model=22, monkey='omega',walkable=None):
    obj_ind = np.concatenate((range(1,16),range(18,33)))
    feat_ind = np.concatenate((range(1,17),range(18,34)))

    # dataname = 'real_gamestate_desp_unnormattn_olobj_omega20241113'
    # dataname = 'real_gamestate_desp_unnormattn_olobj_omega20241206_mean4tiles'
    with open(f'F:\\pacman results\\eye prediction paper figures\\dspmeanattn_{monkey}_test.pkl','rb') as f:
        s_gen,p_attn_ori, p_attn_samples, o_attn_samples = pickle.load(f)

    p_min = np.array([x.min(0) for x in p_attn_samples]).min(0)
    p_max = np.array([x.max(0) for x in p_attn_samples]).max(0)
    o_min = np.array([[x[:,0,:,:].min(),x[:,1,:,:].min()] for x in o_attn_samples]).min(0)
    o_max = np.array([[x[:,0,:,:].max(),x[:,1,:,:].max()] for x in o_attn_samples]).max(0)

    s_ker = einops.rearrange(deformat(s_),'n (nh h) (nw w) feat -> n nh nw (h w) feat', h=2,w=2)[...,feat_ind]
    l1attn_recon = (s_ker[np.newaxis,...]*l1attnW[:,np.newaxis,np.newaxis,np.newaxis,:,:]).sum(-1).sum(-1)
    # s_ker = einops.rearrange(deformat(s_),'n (nh h) (nw w) feat -> n nh nw (h w) feat', h=2,w=2)[...,obj_ind]
    # l1attn_recon = (s_ker[np.newaxis,...]*l1attnW[:,np.newaxis,np.newaxis,np.newaxis,:,:]).sum(-1).sum(-1)

    l1attn_recon = deformat(torch.Tensor(einops.rearrange(l1attn_recon, 'head n h w->n head (h w)')).softmax(-1))
    rcst = []
    for i in tqdm(range(s_.shape[0])):
        gt_attn = get_attns(model,s_[i:i+1],a_[0:1],softmax=False)
        gt_l2attn = gt_attn[1][0,:,0,1:]
        
        w = np.stack((fms[i_model][0][0],fms[i_model][1][0])).squeeze() #[model][head][weight/bias]
        bias = np.stack((fms[i_model][0][1],fms[i_model][1][1])).squeeze() 
        j, ith_dir = find_dir(deformat(s_[i]), walkable)

        wm = np.array([np.stack([walkable2map(recon_attnWM[j][ith_dir][h,:,i],walkable) for i in range(30)],axis=-1) for h in range(2)])
        objattn = (deformat(s_[i])[np.newaxis,...,obj_ind]*wm -o_min.reshape(-1,1,1,1))/(o_max.reshape(-1,1,1,1)-o_min.reshape(-1,1,1,1))
        mc = (recon_AMC[j][ith_dir, :, :]-o_min.reshape(-1,1))/(o_max.reshape(-1,1)-o_min.reshape(-1,1))
        recon_attn = einops.rearrange( (einops.rearrange(objattn,'head (nh h) (nw w) feat -> head nh nw feat (h w)', h=2,w=2).mean(-1)
                      *w[:,np.newaxis,np.newaxis,:30]).sum(-1), 'h nh nw->h (nh nw)') + mc*w[:,30:] + bias.reshape(-1,1)
        recon_attn = recon_attn*(p_max.reshape(-1,1)-p_min.reshape(-1,1))+p_min.reshape(-1,1)
        rcst.append(recon_attn)
    rcst = np.array(rcst)
    l2attn_recon = deformat(torch.Tensor(rcst).softmax(-1))
    
    attn_recon = (l1attn_recon.sum(1)+l2attn_recon.sum(1))*0.25

    return attn_recon

# def recon_attn(recon_attnWM, recon_AMC, fms, s_,a_, model, configs, l1attnW, i_model=15, monkey='omega',walkable=None,):
#     obj_ind = np.concatenate((range(1,16),range(18,33)))
#     feat_ind = np.concatenate((range(1,17),range(18,34)))

#     # dataname = 'real_gamestate_desp_unnormattn_olobj_omega20241113'
#     # dataname = 'real_gamestate_desp_unnormattn_olobj_omega20241206_mean4tiles'
#     with open(f'F:\\pacman results\\eye prediction paper figures\\dspmeanattn_{monkey}_test.pkl','rb') as f:
#         s_gen,p_attn_ori, p_attn_samples, o_attn_samples = pickle.load(f)

#     p_min = np.array([x.min(0) for x in p_attn_samples]).min(0)
#     p_max = np.array([x.max(0) for x in p_attn_samples]).max(0)
#     o_min = np.array([[x[:,0,:,:].min(),x[:,1,:,:].min()] for x in o_attn_samples]).min(0)
#     o_max = np.array([[x[:,0,:,:].max(),x[:,1,:,:].max()] for x in o_attn_samples]).max(0)

#     l1W = (l1attnW.mean(1)[...,:16]+l1attnW.mean(1)[...,16:])/2
#     obj_w = l1W[1,:15]
    
#     s_ker = einops.rearrange(deformat(s_),'n (nh h) (nw w) feat -> n nh nw (h w) feat', h=2,w=2)[...,feat_ind].sum(3)
#     l1attn_recon = ((s_ker[...,:15]+s_ker[...,16:31]) * obj_w[np.newaxis,np.newaxis,np.newaxis,:]).sum(-1)

#     l1attn_recon = deformat(torch.Tensor(einops.rearrange(l1attn_recon, 'n h w->n (h w)')).softmax(-1)) + einops.rearrange((s_ker[...,15]+s_ker[...,31])/2, 'n h w->n (h w)')
#     rcst = []
#     for i in tqdm(range(s_.shape[0])):
#         gt_attn = get_attns(model,s_[i:i+1],a_[0:1],softmax=False)
#         gt_l2attn = gt_attn[1][0,:,0,1:]
        
#         w = np.stack((fms[i_model][0][0],fms[i_model][1][0])).squeeze() #[model][head][weight/bias]
#         bias = np.stack((fms[i_model][0][1],fms[i_model][1][1])).squeeze() 
#         j, ith_dir = find_dir(deformat(s_[i]), walkable)

#         wm = np.array([np.stack([walkable2map(recon_attnWM[j][ith_dir][h,:,i],walkable) for i in range(30)],axis=-1) for h in range(2)])
#         objattn = (deformat(s_[i])[np.newaxis,...,obj_ind]*wm -o_min.reshape(-1,1,1,1))/(o_max.reshape(-1,1,1,1)-o_min.reshape(-1,1,1,1))
#         mc = (recon_AMC[j][ith_dir, :, :]-o_min.reshape(-1,1))/(o_max.reshape(-1,1)-o_min.reshape(-1,1))
#         recon_attn = einops.rearrange( (einops.rearrange(objattn,'head (nh h) (nw w) feat -> head nh nw feat (h w)', h=2,w=2).mean(-1)
#                       *w[:,np.newaxis,np.newaxis,:30]).sum(-1), 'h nh nw->h (nh nw)') + mc*w[:,30:] + bias.reshape(-1,1)
#         recon_attn = recon_attn*(p_max.reshape(-1,1)-p_min.reshape(-1,1))+p_min.reshape(-1,1)
#         rcst.append(recon_attn)
#     rcst = np.array(rcst)
#     l2attn_recon = deformat(torch.Tensor(rcst).softmax(-1))
    
#     attn_recon = (l1attn_recon+l2attn_recon.sum(1))*0.25

#     return attn_recon

def recon_l2attn(recon_attnWM, recon_AMC, fms, s_,a_, i_model=15,monkey='omega',walkable=None, softmax=True):
       
    obj_ind = np.concatenate((range(1,16),range(18,33)))
    feat_ind = np.concatenate((range(1,17),range(18,34)))
    
    X_feat = einops.rearrange((s_[...,feat_ind]),'b (h p1) (w p2) c-> b (h w) (p1 p2 c)', p1=2, p2=2)
    
    with open(f'F:\\pacman results\\eye prediction paper figures\\dspmeanattn_{monkey}_test.pkl','rb') as f:
        s_gen,p_attn_ori, p_attn_samples, o_attn_samples = pickle.load(f)
    
    p_min = np.array([x.min(0) for x in p_attn_samples]).min(0)
    p_max = np.array([x.max(0) for x in p_attn_samples]).max(0)
    o_min = np.array([[x[:,0,:,:].min(),x[:,1,:,:].min()] for x in o_attn_samples]).min(0)
    o_max = np.array([[x[:,0,:,:].max(),x[:,1,:,:].max()] for x in o_attn_samples]).max(0)
    
    rcst = []
    for i in tqdm(range(s_.shape[0])):
        w = np.stack((fms[i_model][0][0],fms[i_model][1][0])).squeeze() #[model][head][weight/bias]
        bias = np.stack((fms[i_model][0][1],fms[i_model][1][1])).squeeze() 
        j, ith_dir = find_dir(deformat(s_[i]), walkable)

        wm = np.array([np.stack([walkable2map(recon_attnWM[j][ith_dir][h,:,i],walkable) for i in range(30)],axis=-1) for h in range(2)])
        objattn = (deformat(s_[i])[np.newaxis,...,obj_ind]*wm -o_min.reshape(-1,1,1,1))/(o_max.reshape(-1,1,1,1)-o_min.reshape(-1,1,1,1))
        mc = (recon_AMC[j][ith_dir, :, :]-o_min.reshape(-1,1))/(o_max.reshape(-1,1)-o_min.reshape(-1,1))
        recon_attn = einops.rearrange( (einops.rearrange(objattn,'head (nh h) (nw w) feat -> head nh nw feat (h w)', h=2,w=2).mean(-1)
                      *w[:,np.newaxis,np.newaxis,:30]).sum(-1), 'h nh nw->h (nh nw)') + mc*w[:,30:] + bias.reshape(-1,1)
        recon_attn = recon_attn*(p_max.reshape(-1,1)-p_min.reshape(-1,1))+p_min.reshape(-1,1)
        rcst.append(recon_attn)
    rcst = np.array(rcst)
    if softmax is True:
        l2attn_recon = deformat(torch.Tensor(rcst).softmax(-1))
    else:
        l2attn_recon = rcst

    return l2attn_recon

# def recon_attn(recon_attnWM, recon_AMC, fms, s_,a_, l1attnW, l1mazecomp, i_model=15,monkey='omega',walkable=None, scale=np.ones(2)):
    
#     obj_ind = np.concatenate((range(1,16),range(18,33)))
#     feat_ind = np.concatenate((range(1,17),range(18,34)))
    
#     X_feat = einops.rearrange((s_[...,feat_ind]),'b (h p1) (w p2) c-> b (h w) (p1 p2 c)', p1=2, p2=2)
    
#     with open(f'F:\\pacman results\\eye prediction paper figures\\dspmeanattn_{monkey}_test.pkl','rb') as f:
#         s_gen,p_attn_ori, p_attn_samples, o_attn_samples = pickle.load(f)
    
#     p_min = np.array([x.min(0) for x in p_attn_samples]).min(0)
#     p_max = np.array([x.max(0) for x in p_attn_samples]).max(0)
#     o_min = np.array([[x[:,0,:,:].min(),x[:,1,:,:].min()] for x in o_attn_samples]).min(0)
#     o_max = np.array([[x[:,0,:,:].max(),x[:,1,:,:].max()] for x in o_attn_samples]).max(0)
    
#     l1attn_recon = deformat(torch.Tensor(
#         ((deformat(X_feat)[np.newaxis,...] * l1attnW[:,np.newaxis,np.newaxis,:]).sum(-1) + l1mazecomp[:,np.newaxis,:])
#         *scale.reshape(-1,1,1)).softmax(-1))
#     l2attn_recon = recon_l2attn(recon_attnWM, recon_AMC, fms, s_,a_, i_model=i_model,monkey=monkey,walkable=walkable, softmax=True)
    
#     attn_recon = (l1attn_recon.sum(0)+l2attn_recon.sum(1))*0.25
#     # attn_recon = (al.sum(0).sum(0)+l2attn_recon.sum(1))*0.25
#     return attn_recon

def recon_attn(recon_attnWM, recon_AMC, fms, s_,a_, l1attnW, l1mazecomp, i_model=15,monkey='omega',walkable=None, scale=np.ones(2),l2attn_recon=None):
    
    obj_ind = np.concatenate((range(1,16),range(18,33)))
    feat_ind = np.concatenate((range(1,17),range(18,34)))
    
    X_feat = einops.rearrange((s_[...,feat_ind]),'b (h p1) (w p2) c-> b (h w) (p1 p2 c)', p1=2, p2=2)
    
    with open(f'F:\\pacman results\\eye prediction paper figures\\dspmeanattn_{monkey}_test.pkl','rb') as f:
        s_gen,p_attn_ori, p_attn_samples, o_attn_samples = pickle.load(f)
    
    p_min = np.array([x.min(0) for x in p_attn_samples]).min(0)
    p_max = np.array([x.max(0) for x in p_attn_samples]).max(0)
    o_min = np.array([[x[:,0,:,:].min(),x[:,1,:,:].min()] for x in o_attn_samples]).min(0)
    o_max = np.array([[x[:,0,:,:].max(),x[:,1,:,:].max()] for x in o_attn_samples]).max(0)
    
    # l1attn_recon = deformat(torch.Tensor(
    #     ((deformat(X_feat)[np.newaxis,...] * l1attnW[:,np.newaxis,np.newaxis,:]).sum(-1) + l1mazecomp[:,np.newaxis,:])
    #     *scale.reshape(-1,1,1)).softmax(-1))
    l1attn_recon = deformat(torch.Tensor(
        ((deformat(X_feat)[np.newaxis,...] * l1attnW[:,np.newaxis,np.newaxis,:]).sum(-1) )
        *scale.reshape(-1,1,1)).softmax(-1))
    
    if l2attn_recon is None:
        l2attn_recon = recon_l2attn(recon_attnWM, recon_AMC, fms, s_,a_, i_model=i_model,monkey=monkey,walkable=walkable, softmax=True)
    
    attn_recon = (l1attn_recon.sum(0)+l2attn_recon.sum(1))*0.25
    # attn_recon = (al.sum(0).sum(0)+l2attn_recon.sum(1))*0.25
    return attn_recon
# In[]
class SR_model():
    def __init__(self,access_counts, w_map, extra_feats=None, device='cpu',lr=0.005):

        self.device = device

        self.w_map = torch.Tensor(w_map).to(device)
        # self.powers = torch.Tensor(np.arange(SR.shape[1])).to(device)
        self.powers = torch.Tensor(np.arange(50)).to(device)

        self.SR = torch.Tensor((access_counts)/(access_counts.sum(-1,keepdims=True))+1e-5).to(device)
        self.b = nn.Parameter(torch.Tensor(np.random.rand(self.SR.shape[0])).to(device))
        self.c = nn.Parameter(torch.Tensor(np.random.rand(self.SR.shape[0])).to(device))
        self.bias = nn.Parameter(torch.Tensor(np.random.rand(1)).to(device))
        
        if extra_feats is not None:
            self.X = torch.Tensor(extra_feats).to(device)
            self.W = nn.Parameter(torch.Tensor(np.random.rand(extra_feats.shape[1])).to(device))
        else:
            self.X = torch.Tensor([0]).to(device)
            self.W = nn.Parameter(torch.Tensor([0]).to(device))
        
        self.optimizer = optim.AdamW([self.b, self.c,self.bias,self.W], lr=lr)
        
    def predict(self):
        discount = self.b.reshape(-1,1) ** self.powers.reshape(1,-1)
        output = (self.bias + (self.c.reshape(-1,1,1)*(discount.view(*discount.shape,1) * self.SR)).sum(0) + self.X@self.W).sum(0)
        return output
    
    def loss(self,pred):
        return ((pred-self.w_map)**2).sum()
    
    def fit(self,epochs=200,print_every=100):
        for ep in range(epochs):
            pred = self.predict()
            loss = self.loss(pred)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            self.b.data.clamp_min_(0.)
            # self.b.data.clamp_max_(1.)
            if ep%print_every==0:
                print(loss)
                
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
            
def dist_to_TopMidLast_Nattned_walkable_tiles(eyex,eyey,s_,a_,inds,model,configs,wall,n_tiles_eye=5,top_n_tiles=10,sub='monkey',df_index=None):
    d = [[] for _ in range(4)]
    for i in tqdm(range(s_.shape[0])):
        if sub=='human':
            vector_ind = inds[i][0]
            if vector_ind-n_tiles_eye<0:
                continue
        else:
            vector_ind = np.where(df_index==inds[i][1])[0][0]
            if vector_ind-n_tiles_eye*25<0:
                continue
        dat1 = s_[i:i+1,...], a_[i:i+1].long()
        # y,loss = m3(dat1,storageID = storageID)
    
        R = deformat(generate_relevance(model,dat1, index=dat1[1]))
        # all_R.append(R)
        
        eyes_ = sample_eyes(eyex,eyey,vector_ind+25,n_tiles_eye,sub)
        if eyes_ is None:
            continue
        r = np.arange(R.shape[0])
        tiles_ = center_of_walkable_tiles_in_attended_patch(R, r, wall,configs)
        
        tile_ind = attn_reshape(R,configs)[tiles_[:,1],tiles_[:,0]].argsort()[-top_n_tiles:]
        d[0].append(cdist(tiles_[tile_ind], eyes_, 'euclidean').min(0))
        
        # middle 5 
        tile_ind = attn_reshape(R,configs)[tiles_[:,1],tiles_[:,0]].argsort()[
                                        tiles_.shape[0]//2-floor(top_n_tiles/2):tiles_.shape[0]//2+ceil(top_n_tiles/2)]
        d[1].append(cdist(tiles_[tile_ind], eyes_, 'euclidean').min(0))
        
        # bottom 5
        tile_ind = attn_reshape(R,configs)[tiles_[:,1],tiles_[:,0]].argsort()[:top_n_tiles]
        d[2].append(cdist(tiles_[tile_ind], eyes_, 'euclidean').min(0))
       
        # random 5
        tile_ind = np.random.choice(tiles_.shape[0],top_n_tiles)
        d[3].append(cdist(tiles_[tile_ind], eyes_, 'euclidean').min(0))
    return d


def dist_to_TopMidLast_Nattned_patches(eyex,eyey,s_,a_,inds,model,configs,wall,
                                       n_tiles_eye=5,top_n_patches=5,sub='monkey',
                                       df_index=None,label='groundtruth',metric='relevance'):
    d = [[] for _ in range(4)]
    # import ipdb;ipdb.set_trace()
    for i in tqdm(range(s_.shape[0])):
        if sub=='human':
            vector_ind = inds[i][0]
            if vector_ind-n_tiles_eye<0:
                continue
        else:
            vector_ind = np.where(df_index==inds[i][1])[0][0]
            if vector_ind-n_tiles_eye*25<0:
                continue
            
        eyes_ = sample_eyes(eyex,eyey,vector_ind+25,n_tiles_eye,sub)
        if eyes_ is None:
            continue
            
        idx1 = np.arange(s_.shape[0])[i:i+1]
        dat1 = s_[idx1,...], a_[idx1].long()
        # y,loss = m3(dat1,storageID = storageID)
        if metric!='layerattn' and metric!='headattn':
            if metric=='relevance':
                if label=='groundtruth':
                    R = generate_relevance(model,dat1, index=dat1[1])
                elif label=='prediction':
                    R = generate_relevance(model,dat1, index=None)
            elif metric=='rollout':
                R = generate_attnrollout(model, dat1)
    
            R = deformat(R)

            d0,d1,d2,d3 = Npatches_distance_kernal(R,top_n_patches,eyes_)
            d[0].append(d0)
            d[1].append(d1)
            d[2].append(d2)
            d[3].append(d3)
            
        elif metric=='layerattn':
            
            for i_d in range(len(d)):
                d[i_d].append([])
            Ar,A_,A = generate_attnrollout_by_layer_and_head(model,dat1)
            Rs = [A[i][0,:,0,1:].mean(0) for i in range(len(A))]
            
            # layer and then head
            for i_h,R_head in enumerate(Rs):
                d0,d1,d2,d3 = Npatches_distance_kernal(R_head,top_n_patches,eyes_)
                # import ipdb;ipdb.set_trace()
                d[0][-1].append(d0)
                d[1][-1].append(d1)
                d[2][-1].append(d2)
                d[3][-1].append(d3)
                
        elif metric=='headattn':
            for i_d in range(len(d)):
                d[i_d].append([])
            Ar,A_,A = generate_attnrollout_by_layer_and_head(model,dat1)
            Rs = [A[i][0,j,0,1:] for i in range(len(A)) for j in range(A[i].shape[1])]
            
            # layer and then head
            for i_h,R_head in enumerate(Rs):
                d0,d1,d2,d3 = Npatches_distance_kernal(R_head,top_n_patches,eyes_)
                # import ipdb;ipdb.set_trace()
                d[0][-1].append(d0)
                d[1][-1].append(d1)
                d[2][-1].append(d2)
                d[3][-1].append(d3)

    return d


def Npatches_distance_kernal(R,top_n_patches,eyes_):
    d=[]
    # top 
    tok_ind = R.argsort()[-top_n_patches:]
    tile_xy = np.concatenate([tokind2coor(x+1) for x in tok_ind])
    d.append(cdist(tile_xy, eyes_, 'euclidean').min(0))
    
    # middle 
    tok_ind = R.argsort()[len(R)//2-floor(top_n_patches/2):len(R)//2+ceil(top_n_patches/2)]
    tile_xy = np.concatenate([tokind2coor(x+1) for x in tok_ind])
    d.append(cdist(tile_xy, eyes_, 'euclidean').min(0))
    
    # bottom 
    tok_ind = R.argsort()[:top_n_patches]
    tile_xy = np.concatenate([tokind2coor(x+1) for x in tok_ind])
    d.append(cdist(tile_xy, eyes_, 'euclidean').min(0))
   
    # random 
    tok_ind = R.argsort()[np.random.choice(len(R),top_n_patches)]
    tile_xy = np.concatenate([tokind2coor(x+1) for x in tok_ind])
    d.append(cdist(tile_xy, eyes_, 'euclidean').min(0))
    return d

def dist_to_all_patches(eyex,eyey,s_,a_,inds,model,configs,wall,
                                       n_tiles_eye=5,sub='monkey',
                                       df_index=None,label='groundtruth',metric='relevance',score=None):
    d = []
    # import ipdb;ipdb.set_trace()
    for i in tqdm(range(s_.shape[0])):
        if sub=='human':
            vector_ind = inds[i][0]
            if vector_ind-n_tiles_eye<0:
                continue
        else:
            vector_ind = np.where(df_index==inds[i][1])[0][0]
            if vector_ind-n_tiles_eye*25<0:
                continue
            
        eyes_ = sample_eyes(eyex,eyey,vector_ind+25,n_tiles_eye,sub)
        if eyes_ is None:
            continue
            
        idx1 = np.arange(s_.shape[0])[i:i+1]
        dat1 = s_[idx1,...], a_[idx1].long()
        # y,loss = m3(dat1,storageID = storageID)
        if metric in ['relevance','rollout']:
            if metric=='relevance':
                if label=='groundtruth':
                    R = generate_relevance(model,dat1, index=dat1[1])
                elif label=='prediction':
                    R = generate_relevance(model,dat1, index=None)
            elif metric=='rollout':
                R = generate_attnrollout(model, dat1)
            elif metric=='score':
                R = score[i]
            R = deformat(R)

            d.append(all_patches_distance_kernal(R,eyes_))

            
        elif metric=='layerattn':
            
            d.append([])
            Ar,A_,A = generate_attnrollout_by_layer_and_head(model,dat1)
            Rs = [A[i][0,:,0,1:].mean(0) for i in range(len(A))]
            
            # layer and then head
            for i_h,R_head in enumerate(Rs):
                d0,d1,d2,d3 = Npatches_distance_kernal(R_head,top_n_patches,eyes_)
                d[-1].append(d)
                
        elif metric=='headattn':
            d.append([])
            Ar,A_,A = generate_attnrollout_by_layer_and_head(model,dat1)
            Rs = [A[i][0,j,0,1:] for i in range(len(A)) for j in range(A[i].shape[1])]
            
            # layer and then head
            for i_h,R_head in enumerate(Rs):
                d[-1].append(all_patches_distance_kernal(R_head,eyes_))
        
        elif metric=='leave1headout':
            
            d.append([])
            Ar,A_,A = generate_attnrollout_by_layer_and_head(model,dat1)
            A_sum = np.sum([A[i][0,j,0,1:] for i in range(len(A)) for j in range(A[i].shape[1])],axis=0)
            Rs = [A_sum-A[i][0,j,0,1:] for i in range(len(A)) for j in range(A[i].shape[1])]
            
            # layer and then head
            for i_h,R_head in enumerate(Rs):
                d[-1].append(all_patches_distance_kernal(R_head,eyes_))

    return d

def dist_to_all_patches_onlynonempty(eyex,eyey,s_,a_,inds,model,configs,wall,
                                       n_tiles_eye=5,sub='monkey',
                                       df_index=None,label='groundtruth',metric='relevance',score=None,shuffle=False):
    d = []
    # import ipdb;ipdb.set_trace()
    for i in tqdm(range(s_.shape[0])):
        if sub=='human':
            vector_ind = inds[i][0]
            if vector_ind-n_tiles_eye<0:
                continue
        else:
            vector_ind = np.where(df_index==inds[i][1])[0][0]
            if vector_ind-n_tiles_eye*25<0:
                continue
            
        eyes_ = sample_eyes(eyex,eyey,vector_ind+25,n_tiles_eye,sub)
        if eyes_ is None:
            continue
            
        idx1 = np.arange(s_.shape[0])[i:i+1]
        dat1 = s_[idx1,...], a_[idx1].long()
        objsum = s_[i,...,1:17].sum(-1)+s_[i,...,18:].sum(-1)
        # y,loss = m3(dat1,storageID = storageID)
        if metric in ['relevance','rollout','score']:
            if metric=='relevance':
                if label=='groundtruth':
                    R = generate_relevance(model,dat1, index=dat1[1])
                elif label=='prediction':
                    R = generate_relevance(model,dat1, index=None)
            elif metric=='rollout':
                R = generate_attnrollout(model, dat1)
            elif metric=='score':
                R = score[i]
            nonempty_tok = np.unique(coor2tokind(np.flipud(np.stack(np.where(deformat(objsum>0))))))
            # import ipdb;ipdb.set_trace()
            # nonempty_tok = np.unique(coor2tokind(x,y))
            
            R = deformat(R)
            R = R[nonempty_tok-1]
            Rind = nonempty_tok[R.argsort()]-1
            if shuffle is True:
                np.random.shuffle(Rind)

            d.append(all_patches_distance_kernal([],eyes_,tok_ind=Rind))


    return d

def all_patches_distance_kernal(R,eyes_,tok_ind=None):
    if tok_ind is None:
        tok_ind = R.argsort()
    tile_xy = np.concatenate([tokind2coor(x+1) for x in tok_ind])
    tile_xy = np.stack([tokind2coor(x+1) for x in tok_ind])
    dists_patches = np.array([cdist(xy, eyes_, 'euclidean').min(0).mean() for xy in tile_xy])
    return dists_patches
    


def heatmap_correlation(eyex,eyey,s_,a_,inds,model,configs,wall,n_tiles_eye=5,
                        sub='monkey',df_index=None,kernel_size=2,corr_ker=4,
                        label='groundtruth',metric='relevance',control=False,score=None):
    corr = []
    shuf_corr=[]
    shuf_obj_corr=[]
    for i in tqdm(range(s_.shape[0])):
        if sub=='human':
            vector_ind = inds[i][0]
            if vector_ind-n_tiles_eye<0:
                continue
        else:
            vector_ind = np.where(df_index==inds[i][1])[0][0]
            if vector_ind-n_tiles_eye*25<0:
                continue
            
        idx1 = np.arange(s_.shape[0])[i:i+1]
        dat1 = s_[idx1,:,:], a_[idx1].long()
        # y,loss = m3(dat1,storageID = storageID)
        
        if metric=='relevance':
            if label=='groundtruth':
                R = generate_relevance(model,dat1, index=dat1[1])
            elif label=='prediction':
                R = generate_relevance(model,dat1, index=None)
        elif metric=='rollout':
            R = generate_attnrollout(model, dat1)
        elif metric=='score':
            R = score[i]
        R = deformat(R)
        R_heat = R.reshape(16,14)
        
        eyes_ = sample_eyes(eyex,eyey,vector_ind+25,n_tiles_eye,sub)
        if eyes_ is None:
            continue
        eyes_ = eyes_/2
        eyes_[:,1] = eyes_[:,1]-1
        eye_heat = np.histogram2d(eyes_[:,0], eyes_[:,1], bins=(np.arange(15)-0.5, np.arange(17)-0.5))[0]/len(eyes_)
        eye_heat = eye_heat.T
        if kernel_size is not None:
            q = ndimage.gaussian_filter(R_heat, sigma=kernel_size)
        else:
            q=R_heat
        # res1 = stats.spearmanr(q.ravel(), eye_heat.ravel())
        # res2 = stats.pearsonr(q.ravel(), eye_heat.ravel())
        
        # corr.append([res1.correlation,res2.correlation])
        
        
        # matrix1 = (eye_heat-eye_heat.mean())/eye_heat.std()
        # matrix2 = (q-q.mean())/q.std()
        matrix1 = eye_heat
        matrix2 = q
        norm_factor = np.sqrt(np.sum(matrix1**2) * np.sum(matrix2**2))
        if norm_factor==0:
            norm_factor += 1e-9
        cross_correlation = (signal.correlate2d(matrix1,matrix2
                            , boundary='fill', mode='same', 
                            fillvalue=0)/norm_factor)[7-corr_ker:7+corr_ker+1,6-corr_ker:6+corr_ker+1]
        
        peak_corr = cross_correlation.max()
        corr.append(peak_corr)
        
        if control==True:
            # control 1
            R_shuf = R.copy()
            np.random.shuffle(R_shuf)
            R_heat = R_shuf.reshape(16,14)
            if kernel_size is not None:
                q = ndimage.gaussian_filter(R_heat, sigma=kernel_size)
            else:
                q=R_heat
            matrix2 = q
            norm_factor = np.sqrt(np.sum(matrix1**2) * np.sum(matrix2**2))
            if norm_factor==0:
                norm_factor += 1e-9
            cross_correlation = (signal.correlate2d(matrix1,matrix2
                                , boundary='fill', mode='same', 
                                fillvalue=0)/norm_factor)[7-corr_ker:7+corr_ker+1,6-corr_ker:6+corr_ker+1]
            peak_corr = cross_correlation.max()
            shuf_corr.append(peak_corr)
            
            # control 2
            obj_tiles = deformat((dat1[0][...,1:17]+dat1[0][...,18:]).sum(-1)).squeeze()
            y,x = np.where(obj_tiles>0)
            tokind = np.unique(coor2tokind([x,y]))-1
            tokind_shuf = tokind.copy()
            np.random.shuffle(tokind_shuf )
            R_obj_shuf = R.copy()
            R_obj_shuf[tokind] = R_obj_shuf[tokind_shuf]
            R_heat = R_obj_shuf.reshape(16,14)
            if kernel_size is not None:
                q = ndimage.gaussian_filter(R_heat, sigma=kernel_size)
            else:
                q=R_heat
            matrix2 = q
            norm_factor = np.sqrt(np.sum(matrix1**2) * np.sum(matrix2**2))
            if norm_factor==0:
                norm_factor += 1e-9
            cross_correlation = (signal.correlate2d(matrix1,matrix2
                                , boundary='fill', mode='same', 
                                fillvalue=0)/norm_factor)[7-corr_ker:7+corr_ker+1,6-corr_ker:6+corr_ker+1]
            peak_corr = cross_correlation.max()
            shuf_obj_corr.append(peak_corr)
            
    if control==True:
        return corr,shuf_corr,shuf_obj_corr
    else:
        return corr    

def heatmap_correlation_slidingwin(eyex,eyey,s_,a_,inds,model,configs,wall,n_tiles_eye=2,
                        sub='monkey',df_index=None,kernel_size=2,corr_ker=4,
                        label='groundtruth',metric='relevance',step=5,seq_len=6):
    PeakCorr=[]
    PearsonCorr=[]
    for i in tqdm(range(s_.shape[0])):
        if sub=='human':
            vector_ind = inds[i][0]
            fpt=1
            if vector_ind-n_tiles_eye-seq_len*fpt<0:
                continue
        else:
            vector_ind = np.where(df_index==inds[i][1])[0][0]
            fpt=25
            if vector_ind-n_tiles_eye*25-seq_len*fpt<0:
                continue
            
        idx1 = np.arange(s_.shape[0])[i:i+1]
        dat1 = s_[idx1,:,:], a_[idx1].long()
        # y,loss = m3(dat1,storageID = storageID)
        
        if metric=='relevance':
            if label=='groundtruth':
                R = generate_relevance(model,dat1, index=dat1[1])
            elif label=='prediction':
                R = generate_relevance(model,dat1, index=None)
        elif metric=='rollout':
            R = generate_attnrollout(model, dat1)
        R = deformat(R)
        
        
        # pacman attended?
        y,x = np.where(deformat(dat1[0])[...,np.array([16,33])]==1)[1:3]
        tokind = coor2tokind([x,y])-1
        R[tokind]=0
        # ghosts attended?
        y,x = np.where(deformat(dat1[0])[...,np.concatenate((np.arange(8,16),np.arange(25,33)))]==1)[1:3]
        tokind = coor2tokind([x,y])-1
        R[tokind]=0
        
        R_heat = R.reshape(16,14)
        seq_peakcorr=[]
        seq_pearsoncorr=[]
        for i_win in range(0,seq_len*fpt+1,step):
            eyes_ = sample_eyes(eyex,eyey,vector_ind+25,n_tiles_eye,sub,offset=-i_win)
            
            if eyes_ is None:
                seq_peakcorr.append(0)
                seq_pearsoncorr.append(0)
                continue
            eyes_ = eyes_/2
            eyes_[:,1] = eyes_[:,1]-1
            eye_heat = np.histogram2d(eyes_[:,0], eyes_[:,1], bins=(np.arange(15)-0.5, np.arange(17)-0.5))[0]/len(eyes_)
            eye_heat = eye_heat.T
            if kernel_size is not None:
                q = ndimage.gaussian_filter(R_heat, sigma=kernel_size)
            else:
                q=R_heat
            # res1 = stats.spearmanr(q.ravel(), eye_heat.ravel())
            # res2 = stats.pearsonr(q.ravel(), eye_heat.ravel())
            
            # corr.append([res1.correlation,res2.correlation])
            
            cross_correlation = (signal.correlate2d((eye_heat-eye_heat.mean())/eye_heat.std(),
                                (q-q.mean())/q.std(), boundary='fill', mode='same', 
                                fillvalue=0)/eye_heat.size)[7-corr_ker:7+corr_ker+1,6-corr_ker:6+corr_ker+1]
            pearson_corr = cross_correlation[corr_ker,corr_ker]
            peak_corr = cross_correlation.max()
            seq_peakcorr.append(peak_corr)
            seq_pearsoncorr.append(pearson_corr)
        PeakCorr.append(seq_peakcorr)
        PearsonCorr.append(seq_pearsoncorr)
    return PeakCorr ,PearsonCorr  

def rollout_components(s_,a_,model,alloutputs=False):
    
    all_terms=[]
    Ar_all=[]
    A_all=[]
    for i in tqdm(range(s_.shape[0])):       
        idx1 = np.arange(s_.shape[0])[i:i+1]
        dat1 = s_[idx1,:,:], a_[idx1].long()
        # y,loss = m3(dat1,storageID = storageID)

        Ar,A_,A = generate_attnrollout_by_layer_and_head(model,dat1)
        # reconA = A[1][0,:,0,:].mean(0)@A[0][0,:,:,1:].mean(0)+A[0][0,:,0,1:].mean(0)+A[1][0,:,0,1:].mean(0)
        terms = np.array([np.linalg.norm(A[1][0,:,0,:].mean(0)@A[0][0,:,:,1:].mean(0)), 
                                         np.linalg.norm(A[0][0,:,0,1:].mean(0)), 
                                         np.linalg.norm(A[1][0,:,0,1:].mean(0))])
        terms = terms/terms.sum()
        all_terms.append(terms)
        Ar_all.append(Ar)
        A_all.append([A[0][0,0,0,1:],A[0][0,1,0,1:],A[1][0,0,0,1:],A[1][0,1,0,1:]])
        
    if alloutputs==False:
        return all_terms
    elif alloutputs==True:
        return all_terms, Ar_all, A_all


def manipulation_experiments(s_,a_,model, non_empty=False,configs=None):
    feat_ind = np.concatenate((range(1,17),range(18,34)))
    
    corr_removeall=[]
    for i in tqdm(range(s_.shape[0])):
        feat_true = deformat(s_[i,...,feat_ind].sum(-1)>0)
        X = s_[i:i+1]
        x, attn, a_v = replace_with_emptytiles_in_attn1(model,X,mode='removeall')
        emb1 = emb_pe_cls(model,X)
        x = from_attn1_to_mlp1(model,x,emb1)
        y,attn,q,k,v = from_mlp1_to_attn2(model,x)
        a_surrogate = attn[0,:,0,1:]
        
        y_o = model.encode[0](emb_pe_cls(model,X))
        y_o,attn_o,_,_,_ = model.encode[1].attn(model.encode[1].norm1(y_o))
        a_origin = attn_o[0,:,0,1:]
        
        if non_empty is False:
            corr_removeall.append([stats.spearmanr(deformat(a_surrogate[0,:]),deformat(a_origin[0,:])).statistic,
                         stats.spearmanr(deformat(a_surrogate[1,:]),deformat(a_origin[1,:])).statistic])
        else:
            # import ipdb;ipdb.set_trace()

            as0 = attn_reshape(deformat(a_surrogate[0,:]), configs)[2:34][feat_true].ravel()
            ao0 = attn_reshape(deformat(a_origin[0,:]), configs)[2:34][feat_true].ravel()
            as1 = attn_reshape(deformat(a_surrogate[1,:]), configs)[2:34][feat_true].ravel()
            ao1 = attn_reshape(deformat(a_origin[1,:]), configs)[2:34][feat_true].ravel()
            corr_removeall.append([stats.spearmanr(as0,ao0).statistic,
                          stats.spearmanr(as1,ao1).statistic])
            # sns.heatmap(deformat(a_surrogate[0,:]).reshape(32,28))
            # plt.show()
            # sns.heatmap(feat_true)
            # plt.show()
    corr_removeall = np.array(corr_removeall)
    
    
    corr_keeppacman=[]
    for i in tqdm(range(s_.shape[0])):
        
        feat_true = deformat(s_[i,...,feat_ind].sum(-1)>0)
        X = s_[i:i+1]
        x, attn, a_v = replace_with_emptytiles_in_attn1(model,X,mode='keeppacman')
        emb1 = emb_pe_cls(model,X)
        x = from_attn1_to_mlp1(model,x,emb1)
        y,attn,q,k,v = from_mlp1_to_attn2(model,x)
        a_surrogate = attn[0,:,0,1:]
        
        y_o = model.encode[0](emb_pe_cls(model,X))
        y_o,attn_o,_,_,_ = model.encode[1].attn(model.encode[1].norm1(y_o))
        a_origin = attn_o[0,:,0,1:]
        
        if non_empty is False:
            corr_keeppacman.append([stats.spearmanr(deformat(a_surrogate[0,:]),deformat(a_origin[0,:])).statistic,
                         stats.spearmanr(deformat(a_surrogate[1,:]),deformat(a_origin[1,:])).statistic])
        else:
            as0 = attn_reshape(deformat(a_surrogate[0,:]), configs)[2:34][feat_true].ravel()
            ao0 = attn_reshape(deformat(a_origin[0,:]), configs)[2:34][feat_true].ravel()
            as1 = attn_reshape(deformat(a_surrogate[1,:]), configs)[2:34][feat_true].ravel()
            ao1 = attn_reshape(deformat(a_origin[1,:]), configs)[2:34][feat_true].ravel()
            corr_keeppacman.append([stats.spearmanr(as0,ao0).statistic,
                          stats.spearmanr(as1,ao1).statistic])
    corr_keeppacman = np.array(corr_keeppacman)
    
    
    corr_shufflepacman=[]
    s_shufflepacman = s_.clone()
    pmind=torch.Tensor([16,33]).long()
    shufind = torch.randperm(s_.shape[0])
    s_shufflepacman[...,pmind] = s_shufflepacman[shufind,...][...,pmind]
    for i in tqdm(range(s_.shape[0])):
        feat_true = deformat(s_[i,...,feat_ind].sum(-1)>0)
        X = s_shufflepacman[i:i+1]
        x, attn, a_v = replace_with_emptytiles_in_attn1(model,X,mode='keeppacman')
        emb1 = emb_pe_cls(model,X)
        x = from_attn1_to_mlp1(model,x,emb1)
        y,attn,q,k,v = from_mlp1_to_attn2(model,x)
        a_surrogate = attn[0,:,0,1:]
        
        y_o = model.encode[0](emb_pe_cls(model,s_[i:i+1]))
        y_o,attn_o,_,_,_ = model.encode[1].attn(model.encode[1].norm1(y_o))
        a_origin = attn_o[0,:,0,1:]
        if non_empty is False:
            corr_shufflepacman.append([stats.spearmanr(deformat(a_surrogate[0,:]),deformat(a_origin[0,:])).statistic,
                         stats.spearmanr(deformat(a_surrogate[1,:]),deformat(a_origin[1,:])).statistic])
        else:
            as0 = attn_reshape(deformat(a_surrogate[0,:]), configs)[2:34][feat_true].ravel()
            ao0 = attn_reshape(deformat(a_origin[0,:]), configs)[2:34][feat_true].ravel()
            as1 = attn_reshape(deformat(a_surrogate[1,:]), configs)[2:34][feat_true].ravel()
            ao1 = attn_reshape(deformat(a_origin[1,:]), configs)[2:34][feat_true].ravel()
            corr_shufflepacman.append([stats.spearmanr(as0,ao0).statistic,
                          stats.spearmanr(as1,ao1).statistic])
    corr_shufflepacman = np.array(corr_shufflepacman)
    
    
    
    # is the attention processing of cls token in the first layer important?
    corr_isolatecls=[]
    for i in tqdm(range(s_.shape[0])):
        feat_true = deformat(s_[i,...,feat_ind].sum(-1)>0)
        X = s_[i:i+1]
        x, attn, a_v = replace_with_emptytiles_in_attn1(model,X,mode='isolatecls')
        emb1 = emb_pe_cls(model,X)
        x = from_attn1_to_mlp1(model,x,emb1)
        y,attn,q,k,v = from_mlp1_to_attn2(model,x)
        a_surrogate = attn[0,:,0,1:]
        
        y_o = model.encode[0](emb_pe_cls(model,s_[i:i+1]))
        y_o,attn_o,_,_,_ = model.encode[1].attn(model.encode[1].norm1(y_o))
        a_origin = attn_o[0,:,0,1:]
        if non_empty is False:
            corr_isolatecls.append([stats.spearmanr(deformat(a_surrogate[0,:]),deformat(a_origin[0,:])).statistic,
                         stats.spearmanr(deformat(a_surrogate[1,:]),deformat(a_origin[1,:])).statistic])
        else:
            as0 = attn_reshape(deformat(a_surrogate[0,:]), configs)[2:34][feat_true].ravel()
            ao0 = attn_reshape(deformat(a_origin[0,:]), configs)[2:34][feat_true].ravel()
            as1 = attn_reshape(deformat(a_surrogate[1,:]), configs)[2:34][feat_true].ravel()
            ao1 = attn_reshape(deformat(a_origin[1,:]), configs)[2:34][feat_true].ravel()
            corr_isolatecls.append([stats.spearmanr(as0,ao0).statistic,
                          stats.spearmanr(as1,ao1).statistic])
    corr_isolatecls = np.array(corr_isolatecls)
    
    
    #  is the exact position of pacman matter or the junction alone enough?
    junction_labels,junctions = assign_junction_labels(s_)
    
    corr_juncpacman=[]
    s_juncpacman = s_.clone()
    pmind=torch.Tensor([16,33]).long()
    for i, junc in enumerate(np.unique(junction_labels)):
        junction_ind = np.where(junction_labels==junc)[0]
        shufind = torch.Tensor(junction_ind)[torch.randperm(len(junction_ind))].long()
        s_juncpacman[shufind.sort().values,...,pmind[0]] = s_[shufind,...,pmind[0]]
        s_juncpacman[shufind.sort().values,...,pmind[1]] = s_[shufind,...,pmind[1]]
    
    shuf_ovrlp = np.mean([np.all(deformat(i[0][...,16]==i[1][...,16])) for i in zip(s_juncpacman,s_)])
    
    for i in tqdm(range(s_.shape[0])):
        feat_true = deformat(s_[i,...,feat_ind].sum(-1)>0)
        X = s_juncpacman[i:i+1]
        x, attn, a_v = replace_with_emptytiles_in_attn1(model,X,mode='keeppacman')
        emb1 = emb_pe_cls(model,X)
        x = from_attn1_to_mlp1(model,x,emb1)
        y,attn,q,k,v = from_mlp1_to_attn2(model,x)
        a_surrogate = attn[0,:,0,1:]
        
        y_o = model.encode[0](emb_pe_cls(model,s_[i:i+1]))
        y_o,attn_o,_,_,_ = model.encode[1].attn(model.encode[1].norm1(y_o))
        a_origin = attn_o[0,:,0,1:]
        
        if non_empty is False:
            corr_juncpacman.append([stats.spearmanr(deformat(a_surrogate[0,:]),deformat(a_origin[0,:])).statistic,
                         stats.spearmanr(deformat(a_surrogate[1,:]),deformat(a_origin[1,:])).statistic])
        else:
            as0 = attn_reshape(deformat(a_surrogate[0,:]), configs)[2:34][feat_true].ravel()
            ao0 = attn_reshape(deformat(a_origin[0,:]), configs)[2:34][feat_true].ravel()
            as1 = attn_reshape(deformat(a_surrogate[1,:]), configs)[2:34][feat_true].ravel()
            ao1 = attn_reshape(deformat(a_origin[1,:]), configs)[2:34][feat_true].ravel()
            corr_juncpacman.append([stats.spearmanr(as0,ao0).statistic,
                          stats.spearmanr(as1,ao1).statistic])
    corr_juncpacman = np.array(corr_juncpacman)
    

    return corr_removeall,corr_keeppacman,corr_shufflepacman,corr_juncpacman,corr_isolatecls


def crowded_effect(s_,a_,model, non_empty=False,configs=None):
    
    feat_ind = np.concatenate((range(1,17),range(18,34)))
    #  is the exact position of pacman matter or the junction alone enough?
    junction_labels,junctions = assign_junction_labels(s_)
    
    corr_pacandcrowd=[]
    for i in tqdm(range(s_.shape[0])):
        feat_true = deformat(s_[i,...,feat_ind].sum(-1)>0)
        X = s_[i:i+1]
        x, attn, a_v = replace_with_emptytiles_in_attn1(model,X,mode='pacandcrowd')
        emb1 = emb_pe_cls(model,X)
        x = from_attn1_to_mlp1(model,x,emb1)
        y,attn,q,k,v = from_mlp1_to_attn2(model,x)
        a_surrogate = attn[0,:,0,1:]
        
        y_o = model.encode[0](emb_pe_cls(model,s_[i:i+1]))
        y_o,attn_o,_,_,_ = model.encode[1].attn(model.encode[1].norm1(y_o))
        a_origin = attn_o[0,:,0,1:]
        if non_empty is False:
            corr_pacandcrowd.append([stats.spearmanr(deformat(a_surrogate[0,:]),deformat(a_origin[0,:])).statistic,
                         stats.spearmanr(deformat(a_surrogate[1,:]),deformat(a_origin[1,:])).statistic])
        else:
            as0 = attn_reshape(deformat(a_surrogate[0,:]), configs)[2:34][feat_true].ravel()
            ao0 = attn_reshape(deformat(a_origin[0,:]), configs)[2:34][feat_true].ravel()
            as1 = attn_reshape(deformat(a_surrogate[1,:]), configs)[2:34][feat_true].ravel()
            ao1 = attn_reshape(deformat(a_origin[1,:]), configs)[2:34][feat_true].ravel()
            corr_pacandcrowd.append([stats.spearmanr(as0,ao0).statistic,
                          stats.spearmanr(as1,ao1).statistic])
    corr_pacandcrowd = np.array(corr_pacandcrowd)
    return corr_pacandcrowd


def sac_time_distribution(eyex,eyey,s_,a_,inds,model,configs,wall,
                                           n_tiles_eye=10,sub='monkey',
                                           df_index=None,label='groundtruth',metric='relevance'):
    d = [[] for _ in range(5)]
    # import ipdb;ipdb.set_trace()
    for i in tqdm(range(s_.shape[0])):
        if sub=='human':
            vector_ind = inds[i][0]
            if vector_ind-n_tiles_eye<0:
                continue
        else:
            vector_ind = np.where(df_index==inds[i][1])[0][0]
            if vector_ind-n_tiles_eye*25<0:
                continue
            
        eyes_ = sample_eyes(eyex,eyey,vector_ind+25,n_tiles_eye,sub,keeplen=True)
        if eyes_ is None:
            continue
            
        idx1 = np.arange(s_.shape[0])[i:i+1]
        dat1 = s_[idx1,...], a_[idx1].long()
        # y,loss = m3(dat1,storageID = storageID)
        if metric in ['relevance','rollout']:
            if metric=='relevance':
                if label=='groundtruth':
                    R = generate_relevance(model,dat1, index=dat1[1])
                elif label=='prediction':
                    R = generate_relevance(model,dat1, index=None)
            elif metric=='rollout':
                R = generate_attnrollout(model, dat1)

            R = deformat(R)
            # patches = np.array([((np.where(np.arange(224).reshape(16,14)==t)[0].item()),np.where(np.arange(224).reshape(16,14)==t)[1].item()) for t in R.argsort()[-5:]])*2+1
            # for j,p in enumerate(patches):
            #     d[j].append(np.sqrt(((eyes_-p)**2).sum(1)))
            tiles = [tokind2coor(R.argsort()[-i]+1) for i in np.arange(1,6)]
            for j,ts in enumerate(tiles):
                d[j].append(np.min([np.sqrt((t-eyes_)**2).sum(1) for t in np.array(ts)],axis=0))
    d = np.array([np.array(x) for x in d])
    return d
            
# In[]
def human_rating_accuracy(human_sel_tiles,eyex,eyey,df_index,model,configs,
                          s_,a_,board_inds,smpl_inds,n_tiles_eye=3):
    
    human_sel_tiles = human_sel_tiles.copy()
    wall = np.pad(deformat(s_[0,:,:,0]),((2,2),(0,0)))    
    model_attn=[]
    shuffle_attn=[]
    for i,s_i in enumerate(smpl_inds):   
        
        # vector_ind = np.where(df_index==s_i)[0][0]
        # fpt=25
        # if vector_ind-n_tiles_eye*fpt<0:
        #     continue
        # eyes_ = sample_eyes(eyex,eyey,vector_ind,n_tiles_eye,'monkey')
        # if eyes_ is None:
        #     continue   
        
        # vector_ind = np.where(df_index==inds[i][1])[0][0]
        dat1 = s_[s_i:s_i+1,:,:], a_[s_i:s_i+1].long()
        # R = deformat(generate_relevance(model,dat1,index=dat1[1]))
        R = deformat(generate_attnrollout(model,dat1))
        # delete pacman pos
        # y,x = np.where(deformat(dat1[0])[...,np.array([16,33])]==1)[1:3]
        # tokind = coor2tokind([x,y])-1
        # R[tokind]=0
        y,x = np.where(deformat(dat1[0])[...,np.array(33)]==1)[1:3]
        for j,h in enumerate(human_sel_tiles):
            human_sel_tiles[j][i].append((int(x),int(y)))
        
        R_full = attn_reshape(R,configs)
        idx_toppatches = R.argsort()[-10:]

        tiles_walkable = center_of_walkable_tiles_in_attended_patch(R, idx_toppatches, wall,configs)
        
        # choose non empth tiles
        feat = np.pad(deformat(s_[s_i,...,np.arange(18,34)]).copy(),((2,2),(0,0),(0,0)))
        attn_mask = np.zeros_like(feat[...,0])
        
        for (x,y) in tiles_walkable:
            attn_mask[y,x] = 1 # attention mask
            
        attn_tiles = np.any(feat==1,axis=-1) * attn_mask 
        
        # all non-empty tiles; for negative control
        feat_tiles = [(x,y) for y,x in zip(*np.where(np.any(feat==1,axis=-1)))] 
        
        topn = min(10,np.sum(attn_tiles!=0))
        sort_i = (R_full*attn_tiles).flatten().argsort()[-topn:]
        
        sort_2d_i = [(x,y) for y, x in zip(*np.unravel_index(sort_i,R_full.shape))]

        shuf_i = np.random.choice(len(feat_tiles),len(sort_i))
        shuf_2d_i = [feat_tiles[x] for x in shuf_i]

        model_attn.append(sort_2d_i)
        shuffle_attn.append(shuf_2d_i)
        
    human_sel_tiles.append(model_attn)
    human_sel_tiles.append(shuffle_attn)
    
    jac_sim = np.zeros((len(human_sel_tiles),len(human_sel_tiles)))
    for i in range(len(human_sel_tiles)):
        for j in range(len(human_sel_tiles)):
            if i!=j:
                corr = [jaccard_similarity(set(x), set(y)) for x,y in zip(human_sel_tiles[i],human_sel_tiles[j])]
                jac_sim[i,j] = np.mean(corr)
                # corr = [dices_coefficient(set(x), set(y)) for x,y in zip(human_attn[i],human_attn[j])]
                # dice_coef[i,j] = np.mean(corr)
    
    dist_h=[]
    for i,s_i in enumerate(smpl_inds):
        # try:
        vector_ind = np.where(df_index==board_inds[s_i][1])[0][0]
        fpt=25
        if vector_ind-n_tiles_eye*fpt<0:
            print('hh')
            continue
        eyes_ = sample_eyes(eyex,eyey,vector_ind+25,n_tiles_eye,'monkey')
        if eyes_ is None:
            print('hh2')
            continue   
    
        dist_h.append([cdist(np.stack(tile_xys[i]), eyes_, 'euclidean').min(0).mean()
                       for tile_xys in human_sel_tiles])
        # except:
        #     import ipdb;ipdb.set_trace()
    return dist_h,jac_sim

    
def human_rating_accuracy_match_size(human_sel_tiles,eyex,eyey,df_index,model,configs,
                          s_,a_,board_inds,smpl_inds,n_tiles_eye=3):
    
    human_sel_tiles = human_sel_tiles.copy()
    wall = np.pad(deformat(s_[0,:,:,0]),((2,2),(0,0)))    
    model_attn=[[] for _ in range(len(human_sel_tiles))]
    shuffle_attn=[[] for _ in range(len(human_sel_tiles))]
    for i,s_i in enumerate(smpl_inds):   
        
        dat1 = s_[s_i:s_i+1,:,:], a_[s_i:s_i+1].long()
        # R = deformat(generate_relevance(model,dat1,index=dat1[1]))
        R = deformat(generate_attnrollout(model,dat1))
        # delete pacman pos
        # y,x = np.where(deformat(dat1[0])[...,np.array([16,33])]==1)[1:3]
        # tokind = coor2tokind([x,y])-1
        # R[tokind]=0
        R_full = attn_reshape(R,configs)
        tiles_walkable = center_of_walkable_tiles_in_attended_patch(R, np.arange(len(R)), wall,configs)
        # choose non empth tiles
        feat = np.pad(deformat(s_[s_i,...,np.arange(18,34)]).copy(),((2,2),(0,0),(0,0)))
        feat_mask = np.zeros_like(feat[...,0])
        for y,x in zip(*np.where(np.any(feat==1,axis=-1))):
            feat_mask[y,x]=1
        R_msk = R_full*feat_mask
        sort_i = R_msk.flatten().argsort()
        feat_i = np.where(feat_mask.flatten()>0)[0]
        
        y,x = np.where(deformat(dat1[0])[...,np.array(33)]==1)[1:3]
        for j,h in enumerate(human_sel_tiles):
            human_sel_tiles[j][i].append((int(x),int(y)))

            topn = len(human_sel_tiles[j][i])
            sel_i = sort_i[-topn:]
        
            sort_2d_i = [(x,y) for y, x in zip(*np.unravel_index(sel_i,R_full.shape))]

            shuf_i = np.random.choice(feat_i, topn)
            shuf_2d_i = [(x,y) for y, x in zip(*np.unravel_index(shuf_i,R_full.shape))]

            model_attn[j].append(sort_2d_i)
            shuffle_attn[j].append(shuf_2d_i)
        
    human_sel_tiles.extend(model_attn)
    human_sel_tiles.extend(shuffle_attn)
    
    jac_sim = np.zeros((len(human_sel_tiles),len(human_sel_tiles)))
    for i in range(len(human_sel_tiles)):
        for j in range(len(human_sel_tiles)):
            if i!=j:
                corr = [jaccard_similarity(set(x), set(y)) for x,y in zip(human_sel_tiles[i],human_sel_tiles[j])]
                jac_sim[i,j] = np.mean(corr)
                # corr = [dices_coefficient(set(x), set(y)) for x,y in zip(human_attn[i],human_attn[j])]
                # dice_coef[i,j] = np.mean(corr)
    
    dist_h=[]
    for i,s_i in enumerate(smpl_inds):
        # try:
        vector_ind = np.where(df_index==board_inds[s_i][1])[0][0]
        fpt=25
        if vector_ind-n_tiles_eye*fpt<0:
            print('hh')
            continue
        eyes_ = sample_eyes(eyex,eyey,vector_ind+25,n_tiles_eye,'monkey')
        if eyes_ is None:
            print('hh2')
            continue   
    
        dist_h.append([cdist(np.stack(tile_xys[i]), eyes_, 'euclidean').min(0).mean()
                       for tile_xys in human_sel_tiles])
        # except:
        #     import ipdb;ipdb.set_trace()
    return dist_h,jac_sim

# In[]
def concat_modeldata_for_attn_analyese(file_inds, model,configs,path='K:/',directory='junction_predict_resortind'):
    
    s_cat = []
    a_cat = []
    al_nopac_cat = []
    al_cat = []
    arl_cat = []
    for i_boardfile in file_inds:
        device = configs['device']
        game_info, action, inds, observation, _, _, s_, a_ = prepare_data(i_boardfile,path,directory,device=device)
        arl,al = attention_all(s_,a_,model)
        
        # remove pacman attention
        i,y,x = np.where(deformat(s_)[...,np.array([16,33])]==1)[:3]
        tokind = coor2tokind([x,y])-1
        al_nopac = np.array(al.copy())
        al_nopac[i,:,tokind]=0
        
        s_cat.append(deformat(s_))
        a_cat.append(deformat(a_))
        al_nopac_cat.append(al_nopac)
        al_cat.append(al)
        arl_cat.append(arl_cat)
    return s_cat,a_cat,al_nopac_cat,al_cat,arl_cat
        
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
# In[] human
if __name__ == '__main__':
    load_file2 = 'F:/pacman results/junction_predict/state_dicts/' + '32humandata-finetuned-nonfocal.pkl'
    with open(load_file2, 'rb') as file:
        log,state_dict,configs = pickle.load(file)
    device='cuda'
    m3_2 = visual2action_3(configs).to(device)
    m3_2.load_state_dict(state_dict)
    
    fn = r'F:\pacman data\junction_predict_human\111111-004_2_tiles_before_junc.csv'
    s_,a_, inds = load_humandata(fn,device=device)

    df = pd.read_pickle(r'F:\data_from_zzh\human\eye_data\111111-004.pkl',compression='xz')
    eyex = df['left_eye_x'].values/25
    eyex[eyex>=15]=eyex[eyex>=15]-1
    eyey = df['left_eye_y'].values/25
    wall = np.pad(deformat(s_[0,:,:,0]),((2,2),(0,0)))
    
    d = dist_to_TopMidLast_Nattned_walkable_tiles(eyex,eyey,s_,a_,inds,m3_2,configs,wall,n_tiles_eye=5,sub='human')
    # d = dist_to_TopMidLast_Nattned_patches(eyex,eyey,s_,a_,inds,m3_2,configs,wall,n_tiles_eye=5,sub='human')
    
    hist_diff(d[0],d[1])
    hist_diff(d[0],d[2])
    hist_diff(d[0],d[3])
    
    plt.bar(np.arange(len(d)),[np.nanmean(np.hstack(x))for x in d])
    plt.show()
    print([np.nanmean(np.hstack(x))for x in d])

# In[] monkey
if __name__ == '__main__':
    load_file2 = 'F:/pacman results/junction_predict/state_dicts/' + '2_2_linear_ker_140sess_2layers_focalloss_24d2h.pkl'
    with open(load_file2, 'rb') as file:
        log,state_dict,configs = pickle.load(file)
    device='cuda'
    m3_2 = visual2action_3(configs).to(device)
    m3_2.load_state_dict(state_dict)
    
    fns_board = os.listdir('K:/junction_predict_resortind')
    fns_eye = os.listdir('K:\\omega_corrected_eyedata\\linear_1\\')
    
    # i_eyefile = 10    
    fn = 'omegaL-16-Feb-2021-1linear-corrected_eyedata.pkl'
    i_boardfile = np.where([fn[:18] in x for x in fns_board])[0][0]
    game_info, action, inds, observation, _, _, s_, a_ = prepare_data(i_boardfile,'K:/','junction_predict_resortind')
    with open('K:\\omega_corrected_eyedata\\linear_1\\'+fn, 'rb') as f:
        eyes,df_ind = pickle.load(f)
    eyex,eyey = eyes.T
    wall = np.pad(deformat(s_[0,:,:,0]),((2,2),(0,0)))
    
    # d = dist_to_TopMidLast_Nattned_walkable_tiles(eyex,eyey,s_,a_,inds,m3_2,configs,wall,n_tiles_eye=5,sub='monkey',df_index=df_ind)
    d = dist_to_TopMidLast_Nattned_patches(eyex,eyey,s_,a_,inds,m3_2,configs,wall,n_tiles_eye=5,sub='monkey',df_index=df_ind)
    # corr =  heatmap_correlation(eyex,eyey,s_,a_,inds,m3_2,configs,wall,n_tiles_eye=5,
    #                         sub='monkey',df_index=df_ind,kernel_size=2,corr_ker=4,
    #                         label='groundtruth',metric='relevance')
    
    hist_diff(d[0],d[1])
    hist_diff(d[0],d[2])
    hist_diff(d[0],d[3],xlim=30)
    
    plt.bar(np.arange(len(d)),[np.nanmean(np.hstack(x))for x in d])
    plt.show()
    print([np.nanmean(np.hstack(x))for x in d])
    
# if __name__ == '__main__':