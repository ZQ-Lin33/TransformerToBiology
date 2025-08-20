# -*- coding: utf-8 -*-
"""
Created on Wed Aug 20 13:30:46 2025

@author: lzq19
"""

import os
CodePath = os.path.dirname(os.path.abspath(__file__))
os.chdir(CodePath)
from attn_eye_correlation_analyses import *
model_paths = os.path.join(CodePath,'omega_models')
eye_data_path = os.path.join(CodePath,'omega_eyedata')
game_data_path = os.path.join(CodePath,'omega_gamedata')
device='cuda'
# In[ paths
test_sess = np.arange(145,153)
fns_eye = os.listdir(eye_data_path)
fns_board = os.listdir(game_data_path)

hr_path = 'F:\\pacman data\\junction_predict_results\\human_rating_set2\\'
eye_data_path2 = 'K:/omega_corrected_eyedata/linear_1/'
fns_eye2 = os.listdir(eye_data_path2)

dfpath = 'F:\\Omega_dataset\\results\\'
dffns = [x for x in os.listdir(dfpath) if 'pFlip' in x]

def recon_l2attn_multilinear(recon_attnWM, recon_AMC, model_paras, s_,a_,model, configs, walkable=walkable,monkey='omega',weight_decrease='power'):
    rcst = []
    feat_ind = np.concatenate((range(1,17),range(18,34)))
    obj_ind = np.concatenate((range(1,16),range(18,33)))
    w = np.array(model_paras).squeeze()
    for i in tqdm(range(s_.shape[0])):
        n_ovl = einops.rearrange(s_[i][...,feat_ind].sum(-1),'(h p1) (w p2)-> (h w) (p1 p2)', p1=2, p2=2) - 1
        n_ovl[n_ovl<0]=0
        n_ovl = deformat(n_ovl.sum(-1))
        
        j, ith_dir = find_dir(deformat(s_[i]), walkable)

        wm = np.array([np.stack([walkable2map(recon_attnWM[j][ith_dir][h,:,i],walkable) for i in range(30)],axis=-1) for h in range(2)])
        objattn = deformat(s_[i])[np.newaxis,...,obj_ind]*wm
        mc = recon_AMC[j][ith_dir, :, :]
        if weight_decrease=='power':
            recon_attn = einops.rearrange( (einops.rearrange(objattn,'head (nh h) (nw w) feat -> head nh nw feat (h w)', h=2,w=2).sum(-2).sum(-1))
                      , 'h nh nw->h (nh nw)')*w[:,0].reshape(-1,1)*w[:,1].reshape(-1,1)**n_ovl.reshape(1,-1) + mc
        elif weight_decrease=='linear':
            recon_attn = einops.rearrange( (einops.rearrange(objattn,'head (nh h) (nw w) feat -> head nh nw feat (h w)', h=2,w=2).sum(-2).sum(-1))
                      , 'h nh nw->h (nh nw)')*(w[:,0].reshape(-1,1)-w[:,1].reshape(-1,1)*n_ovl.reshape(1,-1)) + mc

        rcst.append(recon_attn)
    rcst = np.array(rcst)
    return rcst

# In[] functions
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
    
# In[1.1] model comparison - learning curves/
models = os.listdir(model_paths)
paras = []
f,ax = plt.subplots(1,2,figsize=(20,6))
for i,m in tqdm(enumerate(models)):
    if '_fn' in m:
        load_file = os.path.join(model_paths,m)
        with open(load_file, 'rb') as file:
            log,state_dict,configs = pickle.load(file)  
        n_head = configs['num_heads']
        n_dim = configs['patch_emb_dim']
        n_layer = configs['n_layers']
        
        
        ch = n_head/4
        cd = n_dim/64
        cl = n_layer/6
        ax[0].plot([np.mean(x) for x in getattr(log,'train-acc')], c=[ch,cd,cl])
        ax[1].plot(log.accuracy, c=[ch,cd,cl],label=f'{n_layer}l{n_dim}d{n_head}h')

        
for i,a in enumerate(ax):
    a.tick_params(axis='x', labelsize=30) 
    a.tick_params(axis='y', labelsize=30) 
    
plt.legend(loc='center left', bbox_to_anchor=(1.05, 0.5),fontsize=20)
plt.show()

# In[1.1] model comparison - hyperparameters/
game_info, action, inds, observation, s_, action_n,s_gpu,action_gpu = prepare_concat_data(
                                            test_sess,DataPath,'junction_predict',del_index=None)
B=128
models = [x for x in os.listdir(model_paths) if 'noEmbLN' in x]
model_testacc = np.zeros((4,4,3))*np.nan# layers, dim, head
for i,m in tqdm(enumerate(models)):
    if 'fn' in m:
    # if 'fn' not in m and 'early' not in m:
        load_file = os.path.join(model_paths,m)
        with open(load_file, 'rb') as file:
            log,state_dict,configs = pickle.load(file)
            
        n_head = configs['num_heads']
        n_dim = configs['patch_emb_dim']
        n_layer = configs['n_layers']
        
        model = visual2action_3(configs).to('cuda')
        model.load_state_dict(state_dict)
        
        correct=[]
        with torch.no_grad():
            for i in range(0,ceil(s_gpu.shape[0]/B)*B,B):
                topind = np.minimum(i+B,s_gpu.shape[0])
                dat1 = s_gpu[i:topind,...], action_gpu[i:topind].long()
                y, _ = model(dat1)
                correct.extend(y.argmax(1)==dat1[1])
            
        acc = np.mean(deformat(correct))   
        
        i1 = np.where([x==n_layer for x in [1,2,3,6]])[0] 
        i2 = np.where([x==n_dim for x in [12,24,48,64]])[0]
        i3 = np.where([x==n_head for x in [1,2,4]])[0]
        
        model_testacc[i1,i2,i3]=acc
        
f = plt.figure(figsize=[16,14])
heads=[1,2,4]
for i in range(3):
    plt.plot(np.arange(4),model_testacc[0,:,i],c=[i/5+0.3,i/100*10,i/100*10],
              lw=12,markersize=75,marker='.',alpha=.3,label=f'1L{heads[i]}H')
for i in range(3):
    if i==1:
        a=1
    else:
        a=0.3
    plt.plot(np.arange(4),model_testacc[1,:,i],c=[i/100*10,i/5+0.3,i/100*10],
              lw=12,markersize=75,marker='.',alpha=a,label=f'2L{heads[i]}H')
for i in range(3):
    plt.plot(np.arange(4),model_testacc[2,:,i],c=[i/100*20,i/100*20,i/100*23+0.25],
              lw=12,markersize=75,marker='.',alpha=.3,label=f'3L{heads[i]}H')

plt.plot(np.arange(4),model_testacc[3,:,2],c=[i/4+0.25,i/4+0.25,0],
              lw=12,markersize=75,marker='.',alpha=.3,label=f'6L{heads[i]}H')

a = f.axes[0]
a.tick_params(axis='x', labelsize=40) 
a.tick_params(axis='y', labelsize=40)     
a.set_xticks([0,1,2,3])
a.set_xticklabels([12,24,48,64])

# In[2.1] examples

def plot_example_old(eyex,eyey,i_range,df_ind,board_inds,s_,a_,model,configs,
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
        
        r=1.5
        render_2frame_seq(deformat(dat1[0][0]),hold_on=True,markersize=28/(xlim[1]-xlim[0]))
        if xlim is not None:
            plt.xlim(xlim)
        if ylim is not None:
            plt.ylim(ylim)
        plt.show()
        
        f,ax = render_2frame_seq(deformat(dat1[0][0]),hold_on=True,
                          wallcolor=[1,1,.85,1],tilecolor=[0.03*r,0.114*r,0.345*r,1],markersize=28/(xlim[1]-xlim[0]))
        a = attn_reshape(R1, configs)[2:34,:] 
        alpha_colormap = LinearSegmentedColormap.from_list(
        name='custom_alpha_cmap',
        colors=[(0, 0, 0, 1-alpha*0.1) for alpha in range(0,11)],
        N=a.size)
        
        if vmax is None:
            vmax = attn_reshape(R1, configs)[2:34,:].max()
        if vmin is None:
            vmin = attn_reshape(R1, configs)[2:34,:].min()
        sns.heatmap(a, cmap=alpha_colormap, cbar=False,vmin=vmin, vmax=vmax)
        if highlight_feat==True:
            surr = deformat(dat1[0][0])
            surr[...,np.array([x for x in range(34) if x not in hightligt_layer])]=0
            render_2frame_seq(surr,f=f,ax=ax,plot_wall=False,hold_on=True,markersize=28/(xlim[1]-xlim[0]))

        plt.scatter(eyes_[:,0]+0.5,eyes_[:,1]-2+0.5,color=[0.99,0.35,0.1],alpha=0.35,s=120)
        if xlim is not None:
            plt.xlim(xlim)
        if ylim is not None:
            plt.ylim(ylim)
        plt.show() 

        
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
        
        r=1.5
        render_2frame_seq(deformat(dat1[0][0]),hold_on=True,markersize=28/(xlim[1]-xlim[0]),tilecolor=[.53,.7,.75],wallcolor=[.2,.2,.3],linecolor=[.5,.42,.05])
        if xlim is not None:
            plt.xlim(xlim)
        if ylim is not None:
            plt.ylim(ylim)
        plt.show()
        
        
        a = attn_reshape(R1, configs)[2:34,:] 
        
        tmp = deformat(dat1[0][0]).copy()
        tmp[...,1:17] *= a[:,:,np.newaxis]
        tmp[...,18:] *= a[:,:,np.newaxis]
        f,ax = render_2frame_seq(tmp,continuous=True,hold_on=True,tilecolor=[.5,.7,.75],wallcolor=[.2,.2,.3])
        
        alpha_colormap = LinearSegmentedColormap.from_list(
        name='custom_alpha_cmap',
        colors=[(0, 0, 0, 1-alpha*0.1) for alpha in range(0,11)],
        N=a.size)
        
        if vmax is None:
            vmax = attn_reshape(R1, configs)[2:34,:].max()
        if vmin is None:
            vmin = attn_reshape(R1, configs)[2:34,:].min()
        sns.heatmap(a, cmap=alpha_colormap, cbar=False,vmin=vmin, vmax=vmax)

        plt.scatter(eyes_[:,0]+0.5,eyes_[:,1]-2+0.5,color=[0.99,0.35,0.1],alpha=0.35,s=120, zorder=10)
        if xlim is not None:
            plt.xlim(xlim)
        if ylim is not None:
            plt.ylim(ylim)
        plt.show()     
        
        
m = '140sess_2layers_focalloss_48d2h_noEmbLN_0768b_fn.pkl'
load_file = os.path.join(model_paths,m)
with open(load_file, 'rb') as file:
    log,state_dict,configs = pickle.load(file)
model = visual2action_3(configs).to('cuda')
model.load_state_dict(state_dict)

# select file and load
i_eyefile = 3
fn = fns_eye[i_eyefile]
i_boardfile = np.where([fn[:18] in x for x in fns_board])[0][0]
game_info, action, board_inds, observation, _, _, s_, a_ = prepare_data(i_boardfile,'',game_data_path,device=device)
board_inds = np.array(board_inds)
with open(eye_data_path+fn, 'rb') as f:
    eyes,df_ind = pickle.load(f)
eyex,eyey = eyes.T
plot_example(eyex,eyey,range(222,227),df_ind,board_inds,s_,a_,model,configs,
               n_tiles_eye=3)

i_eyefile = 10
fn = fns_eye[i_eyefile]
i_boardfile = np.where([fn[:18] in x for x in fns_board])[0][0]
game_info, action, board_inds, observation, _, _, s_, a_ = prepare_data(i_boardfile,'',game_data_path,device=device)
board_inds = np.array(board_inds)
with open(eye_data_path+fn, 'rb') as f:
    eyes,df_ind = pickle.load(f)
eyex,eyey = eyes.T
plot_example(eyex,eyey,range(152,154),df_ind,board_inds,s_,a_,model,configs,n_tiles_eye=3,vmin=0)

plot_example(eyex,eyey,range(642,643),df_ind,board_inds,s_,a_,model,configs,
              n_tiles_eye=3,highlight_feat=False,vmax=None,vmin=None)
plot_example(eyex,eyey,range(643,644),df_ind,board_inds,s_,a_,model,configs,
              n_tiles_eye=2,highlight_feat=False,vmax=None,vmin=None)

plot_example(eyex,eyey,range(228,230),df_ind,board_inds,s_,a_,model,configs,
              n_tiles_eye=3,vmin=None,vmax=None,highlight_feat=False,hightligt_layer=[8,12,25,29])

plot_example(eyex,eyey,range(453,458),df_ind,board_inds,s_,a_,model,configs,
              n_tiles_eye=3,vmin=None,vmax=None,highlight_feat=False)


i_eyefile = 18
fn = fns_eye[i_eyefile]
i_boardfile = np.where([fn[:18] in x for x in fns_board])[0][0]
game_info, action, board_inds, observation, _, _, s_, a_ = prepare_data(i_boardfile,'',game_data_path,device=device)
board_inds = np.array(board_inds)
with open(eye_data_path+fn, 'rb') as f:
    eyes,df_ind = pickle.load(f)
eyex,eyey = eyes.T
plot_example(eyex,eyey,range(176,178),df_ind,board_inds,s_,a_,model,configs,
              n_tiles_eye=3,vmin=None,highlight_feat=False)

# In[3.1] averaged correlations 
m = '140sess_2layers_focalloss_48d2h_noEmbLN_0768b_fn.pkl'
load_file = os.path.join(model_paths,m)
with open(load_file, 'rb') as file:
    log,state_dict,configs = pickle.load(file)
model = visual2action_3(configs).to('cuda')
model.load_state_dict(state_dict)

d_rollout=[]
d_shuf=[]
d_rollout_nonempty=[]
d_shuf_nonempty=[]
d_top5_time=[]
t_js=[]
corr_rollout=[]
all_terms=[]
Ar_all=[]
A_all=[]
manip_corrs=[[] for _ in range(5)]
nonempty_tok=[]

for ifile, fn in enumerate(fns_eye):
    if len(np.where([fn[:19] in x for x in fns_board])[0])==0:
        print(f'{ifile} skipped')
        continue
    i_boardfile = np.where([fn[:19] in x for x in fns_board])[0][0]
    game_info, action, inds, observation, _, _, s_, a_ = prepare_data(i_boardfile,'',game_data_path,device=device)
    with open(eye_data_path+fn, 'rb') as f:
        eyes,df_ind = pickle.load(f)
    eyex,eyey = eyes.T

    wall = np.pad(deformat(s_[0,:,:,0]),((2,2),(0,0)))
    
    # averaged correlations 
    d_rollout.append(dist_to_all_patches(eyex+0.5,eyey-1.5,s_,a_,inds,model,
                    configs,wall,n_tiles_eye=3,sub='monkey',df_index=df_ind,metric='rollout'))
    
    shufind = np.random.permutation(s_.shape[0])
    d_shuf.append(dist_to_all_patches(eyex+0.5,eyey-1.5,s_[shufind],a_[shufind],inds,model,
                    configs,wall,n_tiles_eye=3,sub='monkey',df_index=df_ind,metric='rollout'))
    
    # averaged correlations (non-empty tiles only)
    
    d_rollout_nonempty.append(dist_to_all_patches_onlynonempty(eyex+0.5,eyey-1.5,s_,a_,inds,model,
                    configs,wall,n_tiles_eye=3,sub='monkey',df_index=df_ind,metric='rollout'))

    d_shuf_nonempty.append(dist_to_all_patches_onlynonempty(eyex+0.5,eyey-1.5,s_,a_,inds,model,
                    configs,wall,n_tiles_eye=3,sub='monkey',df_index=df_ind,metric='rollout',shuffle=True))
    
    # 20241230 averaged saccade time to top 5 attended patches   
    d_top5_time.append(sac_time_distribution(eyex+0.5,eyey-1.5,s_,a_,inds,model,
                    configs,wall,n_tiles_eye=15,sub='monkey',df_index=df_ind,metric='rollout'))
    
    # joystick time
    i_dffile = np.where([fn[:19] in x for x in dffns])[0][0]
    df = pd.read_csv(dfpath+dffns[i_dffile])
    sortnum = [int(x.split('-')[0])*100000+int(x.split('-')[1])*10000+y for x,y in zip(df.DayTrial,df.Step)]
    df['sortnum'] = sortnum
    df = df.sort_values('sortnum')
    js = df.JoyStick.values.copy()
    js[js!=js]=0;js[js=='down']=1;js[js=='left']=2;js[js=='right']=3;js[js=='up']=4;js=js-1
    
    js_time,skip_junc = sample_joysticktime(js,deformat(a_),inds)
    t_js.append(np.array(js_time)) 
    
    # sample-wise cross correlation
    corr_rollout.append(heatmap_correlation(eyex+0.5,eyey-1.5,s_,a_,inds,model,configs,wall,n_tiles_eye=3,
                                sub='monkey',df_index=df_ind,kernel_size=None,corr_ker=4,
                                label='groundtruth',metric='rollout',control=True))
    
    # expanding attention rollout
    out1,out2,out3 = rollout_components(s_,a_,model,alloutputs=True)
    all_terms.append(np.array(out1))
    Ar_all.append(np.array(out2))
    A_all.append(np.array(out3))
    
    # manipulation
    corr_maze,corr_0,corr_randompacman,corr_junction,corr_isolatecls = manipulation_experiments(s_,a_,model,non_empty=True,configs=configs)
    manip_corrs[0].append(corr_maze)
    manip_corrs[1].append(corr_0)
    manip_corrs[2].append(corr_randompacman)
    manip_corrs[3].append(corr_junction)
    manip_corrs[4].append(corr_isolatecls)

    objsum = s_[...,1:17].sum(-1)+s_[...,18:].sum(-1)
    nonempty_tok.append([np.unique(coor2tokind(np.flipud(np.stack(np.where(deformat(x>0)))))) for x in objsum])

# with open('F:\\pacman results\\eye prediction paper figures\\results20250123_omega.pkl','wb') as f:
#     pickle.dump([d_rollout, d_shuf, d_rollout_nonempty, d_shuf_nonempty,  d_top5_time,  t_js,  corr_rollout,  
#                  all_terms, Ar_all, A_all,  manip_corrs, nonempty_tok] ,f)

# with open('F:\\pacman results\\eye prediction paper figures\\results20250214_dataaugment_omega.pkl','wb') as f:
#     pickle.dump([d_rollout, d_shuf, d_rollout_nonempty, d_shuf_nonempty,  d_top5_time,  t_js,  corr_rollout,  
#                   all_terms, Ar_all, A_all,  manip_corrs, nonempty_tok] ,f)
# In[4] human-model correlation & results
m = '140sess_2layers_focalloss_48d2h_noEmbLN_0768b_fn.pkl'
load_file = os.path.join(model_paths,m)
with open(load_file, 'rb') as file:
    log,state_dict,configs = pickle.load(file)
model = visual2action_3(configs).to('cuda')
model.load_state_dict(state_dict)


game_info, action, board_inds, observation, _, _, s_, a_ = prepare_data(22,game_data_path,'',device=device)
board_inds = np.array(board_inds)
fn = [x for x in fns_eye2 if x[:18] in fns_board[22]]
with open(eye_data_path2+fn[0], 'rb') as f:
    eyes,df_ind = pickle.load(f)
eyex,eyey = eyes.T

hr_fn = os.listdir(hr_path)
human_attn=[]
for f in hr_fn:
    with open(hr_path+f,'rb') as file:
        humandata = pickle.load(file)
        human_attn.append(humandata[0])
n_sub = len(human_attn)

sampleindex = humandata[3]
dist_h, jac_sim = human_rating_accuracy_match_size(human_attn,eyex,eyey,df_ind,model,configs,s_,a_,board_inds,sampleindex,n_tiles_eye=3)
jacsim_combine = np.zeros((n_sub+2,n_sub+2))
jacsim_combine[:n_sub,:n_sub] = jac_sim[:n_sub,:n_sub]
jacsim_combine[:n_sub,n_sub] = jac_sim[:n_sub,n_sub:2*n_sub].mean(0)
jacsim_combine[n_sub,:n_sub] = jac_sim[n_sub:2*n_sub,:n_sub].mean(1)
jacsim_combine[n_sub,1+n_sub] = jac_sim[n_sub:2*n_sub,2*n_sub:3*n_sub].mean()
jacsim_combine[1+n_sub,n_sub] = jac_sim[2*n_sub:3*n_sub,n_sub:2*n_sub].mean()
jacsim_combine[:n_sub,1+n_sub] = jac_sim[:n_sub,2*n_sub:3*n_sub].mean(0)
jacsim_combine[1+n_sub,:n_sub] = jac_sim[2*n_sub:3*n_sub,:n_sub].mean(1)
for i in range(jacsim_combine.shape[0]):
    jacsim_combine[i,i]=jacsim_combine.max()

ax = sns.heatmap(jacsim_combine,annot=False, vmin=0, vmax=0.52)
cbar = ax.collections[0].colorbar
cbar.ax.tick_params(labelsize=15)
plt.show()

f = plt.figure(figsize=[4,8])
dist_mat = np.array(dist_h)
dist_diff = np.concatenate((dist_mat[:,n_sub:2*n_sub]-dist_mat[:,:n_sub], 
                            dist_mat[:,2*n_sub:]-dist_mat[:,:n_sub]),axis=1)
plt.bar(range(2),[dist_diff[:,:10].mean(),dist_diff[:,10:].mean()])
plt.scatter(np.zeros(n_sub,),dist_diff[:,:10].mean(0),color='#123a41')
plt.scatter(np.ones(n_sub,),dist_diff[:,10:].mean(0),color='#123a41')
f.axes[0].tick_params(axis='x', labelsize=20) 
f.axes[0].tick_params(axis='y', labelsize=20) 
f.axes[0].set_xticks([0,1])
f.axes[0].set_yticks(np.arange(-1,3))
plt.show()
# In[] load results
m = '140sess_2layers_focalloss_48d2h_noEmbLN_0768b_fn.pkl'
load_file = os.path.join(model_paths,m)
with open(load_file, 'rb') as file:
    log,state_dict,configs = pickle.load(file)
model = visual2action_3(configs).to('cuda')
model.load_state_dict(state_dict)


game_info, action, inds, observation, _, _, s_, a_ = prepare_data(0,game_data_path,'',device=device)

junc_labels,junctions = assign_junction_labels(s_)
pac_tile = generate_walkable_map(s_)[2:34].astype(int)
walkable = pac_tile.copy()
walkable[13:17,13:15] = 1

with open('F:\\pacman results\\eye prediction paper figures\\results20250123_omega.pkl','rb') as f:
    [d_rollout, d_shuf, d_rollout_nonempty, d_shuf_nonempty,  d_top5_time,  t_js,  corr_rollout,  
                 all_terms, Ar_all, A_all,  manip_corrs,nonempty_tok] = pickle.load(f)
# In[]
d_by_patches = np.array([np.array(x).mean(0) for x in d_rollout])
dshuf_by_patches = np.array([np.array(x).mean(0) for x in d_shuf])
# overall correlation
f = plt.figure(figsize=(16,10))
plt.xscale('log') 
for i in range(d_by_patches.shape[0]):
    plt.plot(np.arange(d_by_patches.shape[1])+1,np.flip(d_by_patches[i,:]),alpha=0.15,color=[.53,.7,.75],lw=5)
plt.plot(np.arange(dshuf_by_patches.shape[1])+1,np.flip(dshuf_by_patches.mean(0)),alpha=.8,color=[.2,.2,.3],lw=7)
plt.plot(np.arange(d_by_patches.shape[1])+1,np.flip(d_by_patches.mean(0)),alpha=1,color=[.53,.7,.75],lw=12)
f.axes[0].tick_params(axis='x', labelsize=50) 
f.axes[0].tick_params(axis='y', labelsize=50) 
plt.show()

delta_gazeProb =  np.mean(np.concatenate([np.array(y)[:,-1]<3 for y in d_rollout] )*1 - np.concatenate([np.array(y)[:,0]<3 for y in d_rollout] )*1)
delta_gazeProb_shuf = np.mean(np.concatenate([np.array(y)[:,-1]<3 for y in d_shuf] )) - np.mean(np.concatenate([np.array(y)[:,0]<3 for y in d_shuf] ))
print(delta_gazeProb)
print(delta_gazeProb_shuf)

patch_ind = np.stack([np.arange(d_by_patches.shape[1]) for _ in range(d_by_patches.shape[0])])
print(stats.spearmanr(patch_ind.ravel(),d_by_patches.ravel()))
print(stats.spearmanr(np.arange(d_by_patches.shape[1]),d_by_patches.mean(0)))
print(stats.spearmanr(patch_ind.ravel(),dshuf_by_patches.ravel()))
print(stats.spearmanr(np.arange(dshuf_by_patches.shape[1]),dshuf_by_patches.mean(0)))

# distribution of correlation
pooled_dist = np.vstack([np.array(x) for x in d_rollout])
pooled_shuf = np.vstack([np.array(x) for x in d_shuf])
corr = [stats.spearmanr(np.arange(pooled_dist.shape[1]), np.flip(x)).statistic for x in pooled_dist]
corrshuf = [stats.spearmanr(np.arange(pooled_shuf.shape[1]), np.flip(x)).statistic for x in pooled_shuf]

f = plt.figure(figsize=(16,12))
plt.axvline(0, color='#123a41', linestyle='--', linewidth=6, label='Mean')
plt.hist(corrshuf,100,color=[.9,0.6,0.65],alpha=0.7)
plt.hist(corr,100,color=[0.2,0.6,0.65],alpha=0.8)
f.axes[0].tick_params(axis='x', labelsize=40) 
f.axes[0].tick_params(axis='y', labelsize=40) 
plt.show()



del_p = np.mean(np.concatenate([(p_gaze(t[1:], sigma=1)-p_gaze(t[:-1], sigma=1))  for t in d_by_patches]))
del_pshuf = np.mean(np.concatenate([(p_gaze(t[1:], sigma=1)-p_gaze(t[:-1], sigma=1))  for t in dshuf_by_patches]))

del_p = np.concatenate([[np.mean(p_gaze(t[1:], sigma=1)-p_gaze(t[:-1], sigma=1)) for t in x] for x in d_rollout_nonempty])
del_pshuf = np.concatenate([[np.mean(p_gaze(t[1:], sigma=1)-p_gaze(t[:-1], sigma=1)) for t in x] for x in d_shuf_nonempty])
# In[3.1.1] averaged correlations (non-empty tiles only)

DistMats=[]
for d_data in [d_rollout_nonempty, d_shuf_nonempty]:
    n_obj = np.concatenate([[len(x) for x in y] for y in d_data])
    N = np.unique(n_obj)
    dist_by_nobj = [[] for _ in range(len(N))]
    for i in d_data:
        for j in i:
            l = len(j)
            dist_by_nobj[np.where(N==l)[0][0]].append(j)
    
    dist_by_nobj = [np.array(x) for x in dist_by_nobj]
    for dbn in dist_by_nobj:
        if dbn.shape[0]>200:
            plt.plot(np.flip(dbn.mean(0)))
    plt.show()
            
    distmat = np.nan*np.zeros((np.sum([x.shape[0] for x in dist_by_nobj]), N.max()))
    i=0
    for dbn in dist_by_nobj:
        n_sample = dbn.shape[0]
        distmat[i:i+n_sample,:dbn.shape[1]] = np.fliplr(dbn)
        i+=n_sample
    DistMats.append(distmat)

f = plt.figure(figsize=(22,12))
p10 = len(n_obj)*0.1
cr = np.sum(distmat==distmat,axis=0)>p10
n_show = np.where(cr)[0][-1]

distmat=DistMats[0]
sem = np.nanstd(distmat[:,:n_show],axis=0)/np.sqrt(np.nansum(distmat[:,:n_show]==distmat[:,:n_show],axis=0)-1)
plt.fill_between(np.arange(n_show)+1,np.nanmean(distmat[:,:n_show]-sem,axis=0), 
                 np.nanmean(distmat[:,:n_show],axis=0)+sem,alpha=0.2,color=[0.,0.,0.])
plt.plot(np.arange(n_show)+1,np.nanmean(distmat[:,:n_show],axis=0),alpha=0.8,color=[0.,0.,0.],lw=5)

distmat=DistMats[1]
sem = np.nanstd(distmat[:,:n_show],axis=0)/np.sqrt(np.nansum(distmat[:,:n_show]==distmat[:,:n_show],axis=0)-1)
plt.fill_between(np.arange(n_show)+1,np.nanmean(distmat[:,:n_show]-sem,axis=0), 
                 np.nanmean(distmat[:,:n_show],axis=0)+sem,alpha=0.2,color=[0.,0.,0.])
plt.plot(np.arange(n_show)+1,np.nanmean(distmat[:,:n_show],axis=0),alpha=0.8,color=[1.,0.65,0.65],lw=5)

f.axes[0].tick_params(axis='x', labelsize=50) 
f.axes[0].tick_params(axis='y', labelsize=50) 


print(stats.spearmanr(np.arange(n_show), np.nanmean(DistMats[0][:,:n_show],axis=0)))
print(stats.spearmanr(np.arange(n_show), np.nanmean(DistMats[1][:,:n_show],axis=0)))

del_p = np.concatenate([[np.mean(p_gaze(t[:-3], sigma=1)-p_gaze(t[1:-2], sigma=1)) for t in x if len(t)>3] for x in d_rollout_nonempty])
del_pshuf = np.concatenate([[np.mean(p_gaze(t[:-3], sigma=1)-p_gaze(t[1:-2], sigma=1)) for t in x if len(t)>3] for x in d_shuf_nonempty])


# In[ joystick time
t_js = np.concatenate(t_js)
print(np.median(t_js/60))

# In[] 20241230 averaged saccade time to top 5 attended patches   
d_top5 = np.concatenate(d_top5_time,axis=1)
d_thres = 3
pr = np.nanmean(d_top5<d_thres,axis=1)

M = 32 # Number of basis functions
mu = np.linspace(-pr.shape[1],0, M)  # Centers of Gaussians
sigma =16# Width of Gaussians
Phi = np.array([gaussian_basis(np.arange(-pr.shape[1],0), mu_i, sigma) for mu_i in mu]).T

w = np.linalg.pinv(Phi).dot(pr.T)

clr = ['a92026','36559c','79ad64','ea9544','dfb531',]
clr = ['a95056','50809c','69bd84','eaa564','dfc571',]
f = plt.figure(figsize=(6,4))
for i in range(5):
    plt.plot(np.arange(-pr.shape[1],0)*1/60,pr[i],label=f'rank {i+1} patch',linewidth=4,color='#'+clr[i])
f.axes[0].tick_params(axis='x', labelsize=20)
f.axes[0].tick_params(axis='y', labelsize=20)
plt.axvline(x=-np.median(t_js/60), linestyle=':',color=[.2,.2,.2],linewidth=3)


plt.legend(fontsize=18,loc='center left', bbox_to_anchor=(1.05, 0.5))
plt.rcParams['svg.fonttype'] = 'path'
plt.savefig('D:\\我的坚果云\\Pacman\\junction action prediction\\2025manuscript1\\panels\\sacprob1-omega.svg',dpi=300) 

f = plt.figure(figsize=(3,4))
cen_idx = np.abs(np.arange(-pr.shape[1],0)/60 + np.median(t_js/60)).argmin()
T = np.arange(-pr.shape[1],0)/60 
t_idx = np.arange(cen_idx-36,cen_idx+36)
for i in range(5):
    plt.plot(T[t_idx], pr[i][t_idx],label=f'rank {i+1} patch',linewidth=4,color='#'+clr[i])
    
for i in range(5):
    plt.scatter(T[t_idx[(Phi@w[:,i:i+1])[t_idx].argmax()]],(Phi@w[:,i:i+1])[t_idx].max()+0.02,marker='v',color='#'+clr[i],s=100)
plt.axvline(x=-np.median(t_js/60), linestyle=':',color=[.2,.2,.2],linewidth=3)
f.axes[0].tick_params(axis='x', labelsize=20) 
f.axes[0].tick_params(axis='y', labelsize=20) 
plt.xlim((T[t_idx[0]],T[t_idx[-1]]))

# In[3.2] sample-wise cross correlation

crss_corr = np.array([np.concatenate([np.array(x[i]) for x in corr_rollout]) for i in range(3)])

f = plt.figure(figsize=(8,12))
plt.bar(np.arange(3),crss_corr.mean(1),color=[.2,.5,.5])
plt.bar(np.arange(1,2),crss_corr.mean(1)[1],color=[.9,.75,.75])
plt.bar(np.arange(2,3),crss_corr.mean(1)[2],color=[.9,.65,.65])
plt.errorbar(np.arange(3), crss_corr.mean(1),crss_corr.std(1)/np.sqrt(crss_corr.shape[1]-1),
             linestyle='',color='black',linewidth=10,mec=[1,0,0],mew=100)
f.axes[0].tick_params(axis='x', labelsize=40) 
f.axes[0].tick_params(axis='y', labelsize=40) 
f.axes[0].set_xticks([0,1,2])
f.axes[0].set_yticks([0,.2,.4,.6])
plt.show()
# In[5] expanding attention rollout
# mode length of each component

all_comp=np.concatenate(all_terms)
clr = ['#e0b46f','#9a535d','#537b93']
fig,ax = plt.subplots(1,3,figsize=(16,3))
panel_name = ['product','attn(1)','attn(2)']
for i,p in enumerate(ax):
    p.hist(all_comp[:,i],100,color=clr[i])
    p.set_title(panel_name[i],fontsize=20)
    p.tick_params(axis='x', labelsize=16) 
    p.tick_params(axis='y', labelsize=16) 
plt.show()
# ratio
norm_ratio = all_comp.T/all_comp.T.sum(0,keepdims=True)
sort_i = norm_ratio[1,:].argsort()
f = plt.figure(figsize=(10,4))
plt.fill_between(np.arange(norm_ratio.shape[1]),0, norm_ratio[0,sort_i], 
                 color=clr[0], alpha=1)
plt.fill_between(np.arange(norm_ratio.shape[1]), norm_ratio[0,sort_i], 
                 norm_ratio[:2,sort_i].sum(0), color=clr[1], alpha=1)
plt.fill_between(np.arange(norm_ratio.shape[1]), norm_ratio[:2,sort_i].sum(0), 
                 norm_ratio[:,sort_i].sum(0), color=clr[2], alpha=1)
f.axes[0].tick_params(axis='x', labelsize=20) 
f.axes[0].tick_params(axis='y', labelsize=20) 
plt.show()

# reconstruction
reconAR = np.concatenate(A_all).sum(1)
oriAR = np.concatenate(Ar_all)
recon_corr = [np.corrcoef(x,y)[0,1] for x,y in zip(reconAR,oriAR)]

f = plt.figure(figsize=(8,12))
plt.hist(recon_corr,100)
f.axes[0].tick_params(axis='x', labelsize=40)
f.axes[0].tick_params(axis='y', labelsize=40)
f.axes[0].set_yticks([5000,10000])
plt.show()

# non-empty corr

netok = [x for y in nonempty_tok for x in y ] 

reconAR = np.concatenate(A_all).sum(1)
oriAR = np.concatenate(Ar_all)
recon_corr = [np.corrcoef(x[i-1],y[i-1])[0,1] for x,y,i in zip(reconAR,oriAR,netok)]

f = plt.figure(figsize=(8,12))
plt.hist(recon_corr,50)
f.axes[0].tick_params(axis='x', labelsize=40) 
f.axes[0].tick_params(axis='y', labelsize=40) 
f.axes[0].set_yticks([5000,10000,15000])
# In[6] linearized model vs original model - l1 attn correlation
m = '140sess_2layers_focalloss_48d2h_linearLN_0768b_fn.pkl'
load_file = os.path.join(model_paths,m)
with open(load_file, 'rb') as file:
    _,state_dict,configs = pickle.load(file)
model_ln = visual2action_3_linearLN(configs).to('cuda')
model_ln.load_state_dict(state_dict, strict=False)

m = '140sess_2layers_focalloss_48d2h_noEmbLN_0768b_fn.pkl'
load_file = os.path.join(model_paths,m)
with open(load_file, 'rb') as file:
    _,state_dict,configs = pickle.load(file)
model = visual2action_3(configs).to('cuda')
model.load_state_dict(state_dict)

l1_corr=[[],[]]

# for ifile, fn in enumerate(fns_eye[:3]):
for ifile, fn in enumerate(fns_eye):
    if len(np.where([fn[:19] in x for x in fns_board])[0])==0:
        print(f'{ifile} skipped')
        continue
    i_boardfile = np.where([fn[:19] in x for x in fns_board])[0][0]
    game_info, action, inds, observation, _, _, s_, a_ = prepare_data(i_boardfile,'',game_data_path,device=device)
    pour
    attn0 = get_allattn(model, s_, a_ )
    attn1 = get_allattn(model_ln, s_, a_ )
    
    l1_corr[0].extend([np.corrcoef(x[0],y[0])[0,1] for x,y in zip(attn0, attn1)]) 
    l1_corr[1].extend([np.corrcoef(x[1],y[1])[0,1] for x,y in zip(attn0, attn1)])


for h in range(2):
    plt.hist(np.array(l1_corr[h]),100)
    plt.show()
# In[6] positional attn component & object weights of the 1st layer attn

m = '140sess_2layers_focalloss_48d2h_linearLN_0768b_fn.pkl'
load_file = os.path.join(model_paths,m)
with néantopen(load_file, 'rb') as file:
    _,state_dict,configs = pickle.load(file)
model_ln = visual2action_3_linearLN(configs).to('cuda')
model_ln.load_state_dict(state_dict, strict=False)

game_info, action, inds, observation, _, _, s_, a_ = prepare_data(0,game_data_path,'',device=device)


X = s_[250:251,...]
b_attn = attn_baseline(model_ln,X, linearized_model=True)
f_attn = feat_attn(model_ln,X,linearized_model=True)
w_attn = [b+f for b,f in zip(b_attn,f_attn)]
a_ori = get_allattn(model,X,a_[0:1],softmax=False)
lr = LinearRegression()
lr.fit(w_attn[1].reshape(-1,1),a_ori[0,1])

X = s_[550:551,...]
b_attn = attn_baseline(model_ln,X, linearized_model=True)
f_attn = feat_attn(model_ln,X,linearized_model=True)
w_attn = [b+f for b,f in zip(b_attn,f_attn)]
a_ori = get_allattn(model,X,a_[0:1],softmax=False)
plt.plot(lr.predict(w_attn[1].reshape(-1,1)))
plt.plot(a_ori[0,1])


# visualize baseline attention
walls_state = deformat(s_[0].clone())
walls_state[...,1:17]=0
walls_state[...,18:]=0

for h in range(2):
    overlay_attn_on_seq(walls_state, attn_reshape(b_attn[h], configs)[2:34,:],hold_on=True)


ker_feat = np.array(attn_ker_feat_linearizedLN(model_ln))
ker_reshape = turn_ker_into_patches(ker_feat,configs) # frame,feat,head,tile
ker_r2 = einops.rearrange(ker_reshape, 'frame feat head (ker0 ker1)->head (frame feat) ker0 ker1' ,ker0=2)

ker4plot = einops.rearrange(ker_r2, 'head (frame feat) ker0 ker1 -> head (frame ker0) (feat ker1)', feat=16)

# horizontal plot
for i in range(ker4plot.shape[0]):
    plt.figure(figsize=(17,2))
    ax = sns.heatmap(ker4plot[i,...])
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=20) 
    plt.show()
    
# In[] l1 attn weight by value (linearized model)
sort_by_value=np.array([17,9,10,13,14,12,16,2,5,3,8,11,15,7,4,6])-2
actual_value = [2,3,4,5,8,8,8,12,17]


for h in range(2):
    clr1=[0,.5,.7]
    f = plt.figure(figsize=[7,5])
    plt.plot(ker_reshape.mean(0).mean(-1)[:,h][sort_by_value],color=clr1)
    plt.scatter(np.repeat(np.arange(16),4),einops.rearrange(ker_reshape[0,[sort_by_value[:]],h,:].squeeze(),
                'feat tile->(feat tile)',feat=16,tile=4),marker='D', facecolors='none',edgecolors=clr1,linewidths=1.5,s=15,alpha=0.5,label='t=-2')
    plt.scatter(np.repeat(np.arange(16),4),einops.rearrange(ker_reshape[1,[sort_by_value[:]],h,:].squeeze(),
                'feat tile->(feat tile)',feat=16,tile=4),marker='D', facecolors='none',edgecolors=clr1,linewidths=1.5,s=15,label='t=-1')
    f.axes[0].tick_params(axis='y',labelsize=20)
    plt.axhline(y=0, linestyle=':',color=[.5,.5,.5],linewidth=2)
    if h==1:
        plt.ylim([-9 , 13.5])
    else:
        plt.ylim([-54 , 81])
    color=[.4,.4,.45]
    ax2 = f.axes[0].twinx()
    ax2.bar(np.arange(7,16), actual_value,lw=3,alpha=0.7,color=color)
    ax2.tick_params(axis='y', labelcolor=color,color=color)
    ax2.set_ylim([-12, 18])
    ax2.spines['right'].set_color(color)
    ax2.tick_params(axis='y',labelsize=20)
    
    f.axes[0].spines['top'].set_visible(False)
    ax2.spines['top'].set_visible(False)
    f.axes[0].spines['right'].set_visible(False)
    # plt.scatter(np.repeat(np.arange(16),8),ker_feat[1:],marker='d')
    plt.show()
# In[] average 1st layer attention (augmentative computation)

attn_mean = np.zeros(16)
f_count = np.zeros(16)

B = 128
# for i_boardfile in np.arange(0,135):
#     print(i_boardfile)
#     game_info, action, inds, observation, _, _, s_, a_ = prepare_data(i_boardfile,
#                             game_data_path,'',device=device)
#     # break
#     for i in tqdm(range(0,ceil(s_.shape[0]/B)*B,B)):
#         X = s_[i:i+B]
#         _,attn,_,_,_ = from_in_to_attn1(model,X)

#         for i_feat in range(1,17): 
#             if i_feat == 16:
#                 tmp = feat_mean_1stlayer_attn([i_feat,i_feat+17],X,attn,head=0)
                
#                 attn_mean[i_feat-1] = (attn_mean[i_feat-1]*f_count[i_feat-1] + np.sum(tmp))/np.clip((f_count[i_feat-1]+len(tmp)),1e-9,np.inf)
#                 f_count[i_feat-1] += len(tmp)
#             else:
#                 tmp = feat_mean_1stlayer_attn([i_feat,i_feat+17],X,attn,head=1)
                
#                 attn_mean[i_feat-1] = (attn_mean[i_feat-1]*f_count[i_feat-1] + np.sum(tmp))/np.clip((f_count[i_feat-1]+len(tmp)),1e-9,np.inf)
#                 f_count[i_feat-1] += len(tmp)
        
        

# with open('F:\\pacman results\\eye prediction paper figures\\mean_bottomupattn_detron.pkl','wb') as f:
#     pickle.dump((attn_mean,f_count),f)
    
with open('F:\\pacman results\\eye prediction paper figures\\mean_bottomupattn_omega.pkl','rb') as f:
    (attn_mean,f_count) = pickle.load(f)
    
sort_by_value=np.array([7,8,11,12,10,14,0,3,1,6,5,13,9,2,4,15])
actual_value = [2,3,4,5,8,8,8,12,17]
f = plt.figure(figsize=[7.5,5])
plt.bar(range(15),attn_mean[sort_by_value][:-1])
# tmp = ker_reshape.mean(0).mean(-1)
# plt.bar(range(15),tmp[sort_by_value,1][:-1])
f.axes[0].tick_params(axis='y',labelsize=20)

color=[1,0,0]
ax2 = f.axes[0].twinx()
ax2.plot(range(6,15), actual_value, color=color,lw=3,alpha=0.7)
ax2.tick_params(axis='y', labelcolor=color,color=color)
ax2.set_ylim([-15,17])
ax2.spines['right'].set_color(color)
ax2.tick_params(axis='y',labelsize=20)

f.axes[0].spines['top'].set_visible(False)
ax2.spines['top'].set_visible(False)
f.axes[0].spines['right'].set_visible(False)
plt.show()

f = plt.figure(figsize=[1,5])
plt.bar(range(2),[0,attn_mean[sort_by_value][-1]])
f.axes[0].tick_params(axis='y',labelsize=20)
f.axes[0].spines['top'].set_visible(False)
f.axes[0].spines['right'].set_visible(False)

# In[] l1 head 2 attn scatter plot against value
m = '140sess_2layers_focalloss_48d2h_noEmbLN_0768b_fn.pkl'
load_file = os.path.join(model_paths,m)
with open(load_file, 'rb') as file:
    log,state_dict,configs = pickle.load(file)
model = visual2action_3(configs).to('cuda')
model.load_state_dict(state_dict)

attn_by_obj = [[] for _ in range(15)]
for ifile, fn in enumerate(fns_eye):
    if len(np.where([fn[:19] in x for x in fns_board])[0])==0:
        print(f'{ifile} skipped')
        continue
    i_boardfile = np.where([fn[:19] in x for x in fns_board])[0][0]
    game_info, action, inds, observation, _, _, s_, a_ = prepare_data(i_boardfile,'',game_data_path,device=device)

    l1h2_attn = get_allattn(model, s_, a_ )[:,1,:]

    obj_tiles = deformat(s_[...,1:16]+s_[...,18:33]).squeeze()
    
    for i in tqdm(range(s_.shape[0])):
        for j in range(15):
            ind = np.array(coor2tokind(np.flipud(np.stack(np.where(obj_tiles[i,...,j]>0)))))-1
            if len(ind)>0:
                attn_by_obj[j].extend(l1h2_attn[i,ind])

sort_by_value=np.array([7,8,11,12,10,14,0,3,1,6,5,13,9,2,4,15])
actual_value = [0,0,0,0,0,0,2,3,4,5,8,8,8,12,17,0]

for i,v in zip(sort_by_value,actual_value[:-1]):
    plt.scatter([v]*300,attn_by_obj[i][:300])
    
# In[] manipulation
mcorrs = [np.concatenate(x) for x in manip_corrs]

with open('F:\\pacman results\\eye prediction paper figures\\manipulation_omega.pkl','wb') as f:
    pickle.dump(mcorrs,f)
    
# with open('F:\\pacman results\\eye prediction paper figures\\manipulation_omega.pkl','rb') as f:
#     mcorrs = pickle.load(f)

mean_corr = np.array([x.mean(0) for x in mcorrs])
sem_corr = np.array([x.std(0)/np.sqrt(x.shape[0]-1) for x in mcorrs])
f = plt.figure(figsize=[9,7])
plt.bar(np.arange(4)-0.2,mean_corr[:4,0],width=0.4,label='head 1')
plt.errorbar(np.arange(4)-0.2,mean_corr[:4,0],sem_corr[:4,0],linestyle='',mew=100,linewidth=10)
plt.bar(np.arange(4)+0.2,mean_corr[:4,1],width=0.4,label='head 2')
plt.errorbar(np.arange(4)+0.2,mean_corr[:4,1],sem_corr[:4,1],linestyle='',mew=100,linewidth=10)
f.axes[0].tick_params(axis='x', labelsize=30)
f.axes[0].tick_params(axis='y', labelsize=30)
plt.legend(fontsize=25,loc='center left', bbox_to_anchor=(1.05, 0.5))
# plt.rcParams['svg.fonttype'] = 'path'
# plt.savefig('F:\\pacman results\\eye prediction paper figures\\manipulation-detron.svg',dpi=300)

plt.rcParams['svg.fonttype'] = 'path'
plt.savefig(f'D:\\我的坚果云\\Pacman\\junction action prediction\\2025manuscript1\\panels\\manipulation-omega.svg',dpi=300) 

# In[] attn weight map: maze+feat
# m = '140sess_2layers_focalloss_48d2h_noEmbLN_0768b_fn.pkl'
# load_file = os.path.join(model_paths,m)
# with open(load_file, 'rb') as file:
#     log,state_dict,configs = pickle.load(file)
# model = visual2action_3(configs).to('cuda')
# model.load_state_dict(state_dict)

# i_boardfile=0
# game_info, action, inds, observation, _, _, s_, a_ = prepare_data(i_boardfile,test_gamedatapath,'',device=device)

# junc_labels,junctions = assign_junction_labels(s_)
# pac_tile = generate_walkable_map(s_)[2:34].astype(int)
# walkable = pac_tile.copy()
# walkable[13:17,13:15] = 1
# juncs = np.flipud(np.array(junctions)).T

# AttnWeightMap = []
# AttnMazeComp = []
# for j,junc in enumerate(juncs):
#     print(j)
#     tmp_junc = []
#     tmp_maze_j=[]
#     for d in range(4):
#         if d == 0:
#             move = np.array([0,-1])
#         elif d == 1:
#             move = np.array([-1,0])
#         elif d == 2:
#             move = np.array([1,0])
#         elif d == 3:
#             move = np.array([0,1])
#         pac = junc + move
#         pac1 = pac+move
#         if pac_tile[pac[1],pac[0]]!=1:
#             continue
#         # pass sanity check

#         s0 = torch.zeros_like(s_[0:1])
#         s0[...,0] = s0[...,17] = s_[0,...,0] # wall
#         s0[0,pac[1],pac[0],33] = 1 # pacman
#         s0[0,pac1[1],pac1[0],16] = 1 # pacman
#         A = get_attns(model,s0,a_,softmax=False)
#         tmp_maze_j.append(A[1][0,:,0,1:])
        
#         tmp_junc.append([])
#         for obj in tqdm(np.concatenate((range(1,16),range(18,33)))):
#             tmp_junc[-1].append([])
#             for i_walk in range(walkable.sum()):
#                 obj_y, obj_x = np.where(walkable==1)[0][i_walk],np.where(walkable==1)[1][i_walk]
                
#                 s1 = torch.zeros_like(s_[0:1])
#                 s1[...,0] = s1[...,17] = s_[0,...,0] # wall
#                 s1[0,pac[1],pac[0],33] = 1 # pacman
#                 s1[0,pac1[1],pac1[0],16] = 1 # pacman
                
#                 s1[0,obj_y,obj_x,obj]=1
                
#                 A = get_attns(model,s1,a_,softmax=False)
#                 # tmp_junc[-1][-1].append(A[1][0,:,0,1:]-tmp_maze_j[-1][-1])
#                 tmp_junc[-1][-1].append(A[1][0,:,0,1:])
                
#     AttnWeightMap.append(np.array(tmp_junc))
#     AttnMazeComp.append(np.array(tmp_maze_j))

# with open('F:\\pacman results\\eye prediction paper figures\\maze_obj_weightmap_detron20241113.pkl','wb') as f:
#     pickle.dump([AttnWeightMap,AttnMazeComp],f)

# In[] linear models - dataset

m = '140sess_2layers_focalloss_48d2h_noEmbLN_0768b_fn.pkl'
load_file = os.path.join(model_paths,m)
with open(load_file, 'rb') as file:
    log,state_dict,configs = pickle.load(file)
model = visual2action_3(configs).to('cuda')
model.load_state_dict(state_dict)

i_boardfile=0
game_info, action, inds, observation, _, _, s_, a_ = prepare_data(i_boardfile,game_data_path,'',device=device)

pac_tile = generate_walkable_map(s_)[2:34].astype(int)
walkable = pac_tile.copy()
walkable[13:17,13:15] = 1

junc_labels,junctions = assign_junction_labels(s_)
juncs = np.flipud(np.array(junctions)).T

with open('F:\\pacman results\\eye prediction paper figures\\maze_obj_weightmap_omega20241113.pkl','rb') as f:
    [AttnWeightMap,AttnMazeComp] = pickle.load(f)

patchID = np.repeat(np.repeat(np.arange(0,224).reshape(16,14),2,axis=0),2,axis=1)
patchID = patchID[walkable==1]

p=[]
for i_walk in range(walkable.sum()):
    obj_y, obj_x = np.where(walkable==1)[0][i_walk],np.where(walkable==1)[1][i_walk]
    p.append(coor2tokind((obj_x,obj_y)))
p = np.array(p)

attnWM = []
attnWM_nospatial = []
attnWM_nospatial_mean = []
for j,awm in enumerate(AttnWeightMap):
    attnWM.append(einops.rearrange(([awm[:,:,i,:,p[i]-1] for i in range(len(p))]), 't d f h->d h t f'))
    attnWM_nospatial.append(einops.rearrange(([awm[:,:,i,:,p[i]-1] - AttnMazeComp[j][:,np.newaxis,:,p[i]-1] for i in range(len(p))]), 't d f h->d h t f'))
    tmp = einops.rearrange(([awm[:,:,i,:,p[i]-1] - AttnMazeComp[j][:,np.newaxis,:,p[i]-1] for i in range(len(p))]), 't d f h->d h t f')
    for i_p in np.unique(patchID):
        tmp[:,:,patchID==i_p,:] = tmp[:,:,patchID==i_p,:].mean(2,keepdims=True)
    attnWM_nospatial_mean.append(tmp)

feat_ind = np.concatenate((range(1,17),range(18,34)))
obj_ind = np.concatenate((range(1,16),range(18,33)))

sess = [np.arange(100,112),np.arange(120,122)]
for d, dataset in enumerate(['train','test']):
    
    game_info, action, inds, observation, _, _, s_, a_ = prepare_concat_data(sess[d], game_data_path, '',del_index=None)
    s_ = deformat(s_)

    
    
    attn_all = get_allattn(model, torch.Tensor(s_).to('cuda'), 
                           torch.Tensor(np.ones(s_.shape[0])).to('cuda'),softmax=False)
    # 1
    p_attn_samples=[]
    o_attn_samples=[]
    p_attn_ori=[]
    s_gen=[]
    for i in tqdm(range(s_.shape[0])):
        j,ith_dir = find_dir(s_[i], walkable)
        if ith_dir==-1:
            continue
        
        non_emp_t = np.fliplr(np.array(np.where(s_[i][...,feat_ind].sum(-1)>0)).T)
        non_emp_p = set([coor2tokind(pos) for pos in non_emp_t])
        wl_t = np.fliplr(np.array(np.where(walkable==1)).T)
        wl_p = set([coor2tokind(pos) for pos in wl_t])
        
        
        weightmap = np.array([[walkable2map(y[:,i],walkable) for i in range(y.shape[1])] for y in attnWM[j][ith_dir]])
        weightmap = einops.rearrange(weightmap, 'head obj height width->head height width obj')
        obj_weight = s_[i:i+1,...,obj_ind]*weightmap
        ol_obj = deformat((((s_[i:i+1,...,1:16]+s_[i:i+1,...,18:33])>0)*1).sum(-1)>1)
        ol_obj = deformat(s_[i:i+1,:,:,obj_ind])*(ol_obj==1)[...,np.newaxis]*weightmap
        
        mazeweight_p = AttnMazeComp[j][ith_dir]
        mazeweight_t = np.array([attn_reshape(x, configs)[2:34] for x in mazeweight_p])
        mazeweight_x_obj = s_[i:i+1,:,:,obj_ind] * mazeweight_t[...,np.newaxis]
        
        if dataset=='train':
            if len(wl_p)>1.5*len(non_emp_p):
                emp_p = np.random.choice(list(wl_p.difference(non_emp_p)),len(non_emp_p)//2,replace=False)
                sel_p = np.concatenate((emp_p,list(non_emp_p)))
            else:
                sel_p = wl_p
        elif dataset=='test':
            sel_p = np.array(list(non_emp_p))
            
        patch_attn = []
        obj_attn = []
        # for p in non_emp_p:
        for p in sel_p:
            s_p = s_[i:i+1].copy()
            s_p[...,obj_ind]=0
            crs = tokind2coor(p)
            y_ = np.array(crs)[:,1]-2
            x_ = np.array(crs)[:,0]
            s_p[:,y_,x_,:] = s_[i:i+1,y_,x_,:] 
            
            patch_attn.append(get_attns(model, torch.Tensor(s_p).to('cuda'), a_[:1], softmax=False)[1][0,:,0,p])
            obj_attn.append(np.concatenate([obj_weight[:,y_,x_,:], 
                                            mazeweight_x_obj[:,y_,x_,:], 
                                            ol_obj[:,y_,x_,:],
                                            mazeweight_t[:,y_,x_,np.newaxis]],axis=-1)) # 2 heads, 4 tiles, 91 features
            
        patch_attn = np.array(patch_attn)
        obj_attn = np.array(obj_attn)
        p_attn_samples.append(patch_attn)
        o_attn_samples.append(obj_attn)
        p_attn_ori.append(attn_all[i,2:,sel_p-1])
        s_gen.append(s_[i])
    s_gen = np.stack(s_gen,axis=0)
    with open(f'F:\\pacman results\\eye prediction paper figures\\rawattn_omega_{dataset}.pkl','wb') as f:
        pickle.dump([s_gen,p_attn_ori, p_attn_samples, o_attn_samples],f)
        
    # 2
    p_attn_samples=[]
    o_attn_samples=[]
    p_attn_ori=[]
    s_gen=[]
    for i in tqdm(range(s_.shape[0])):
        j,ith_dir = find_dir(s_[i], walkable)
        if ith_dir==-1:
            continue
        
        non_emp_t = np.fliplr(np.array(np.where(s_[i][...,feat_ind].sum(-1)>0)).T)
        non_emp_p = set([coor2tokind(pos) for pos in non_emp_t])
        wl_t = np.fliplr(np.array(np.where(walkable==1)).T)
        wl_p = set([coor2tokind(pos) for pos in wl_t])
        
        
        weightmap_nosp = np.array([[walkable2map(y[:,i],walkable) for i in range(y.shape[1])] for y in attnWM_nospatial[j][ith_dir]])
        weightmap_nosp  = einops.rearrange(weightmap_nosp , 'head obj height width->head height width obj')
        obj_weight = s_[i:i+1,...,obj_ind]*weightmap_nosp 
        ol_obj = deformat((((s_[i:i+1,...,1:16]+s_[i:i+1,...,18:33])>0)*1).sum(-1)>1)
        ol_obj = deformat(s_[i:i+1,:,:,obj_ind])*(ol_obj==1)[...,np.newaxis]*weightmap_nosp
        
        mazeweight_p = AttnMazeComp[j][ith_dir]
        mazeweight_t = np.array([attn_reshape(x, configs)[2:34] for x in mazeweight_p])
        mazeweight_x_obj = s_[i:i+1,:,:,obj_ind] * mazeweight_t[...,np.newaxis]
        if dataset=='train':
            if len(wl_p)>1.5*len(non_emp_p):
                emp_p = np.random.choice(list(wl_p.difference(non_emp_p)),len(non_emp_p)//2,replace=False)
                sel_p = np.concatenate((emp_p,list(non_emp_p)))
            else:
                sel_p = wl_p
        elif dataset=='test':
            sel_p = np.array(list(non_emp_p))
            
        patch_attn = []
        obj_attn = []
        # for p in non_emp_p:
        for p in sel_p:
            s_p = s_[i:i+1].copy()
            s_p[...,obj_ind]=0
            crs = tokind2coor(p)
            y_ = np.array(crs)[:,1]-2
            x_ = np.array(crs)[:,0]
            s_p[:,y_,x_,:] = s_[i:i+1,y_,x_,:] 
            
            patch_attn.append(get_attns(model, torch.Tensor(s_p).to('cuda'), a_[:1], softmax=False)[1][0,:,0,p])
            obj_attn.append(np.concatenate([obj_weight[:,y_,x_,:], 
                                            mazeweight_x_obj[:,y_,x_,:], 
                                            ol_obj[:,y_,x_,:],
                                            mazeweight_t[:,y_,x_,np.newaxis]],axis=-1)) # 2 heads, 4 tiles, 91 features
            
        patch_attn = np.array(patch_attn)
        obj_attn = np.array(obj_attn)
        p_attn_samples.append(patch_attn)
        o_attn_samples.append(obj_attn)
        p_attn_ori.append(attn_all[i,2:,sel_p-1])
        s_gen.append(s_[i])
    s_gen = np.stack(s_gen,axis=0)
    with open(f'F:\\pacman results\\eye prediction paper figures\\dspattn_omega_{dataset}.pkl','wb') as f:
        pickle.dump([s_gen,p_attn_ori, p_attn_samples, o_attn_samples],f)
        
    # 3
    p_attn_samples=[]
    o_attn_samples=[]
    p_attn_ori=[]
    s_gen=[]
    for i in tqdm(range(s_.shape[0])):
        j,ith_dir = find_dir(s_[i], walkable)
        if ith_dir==-1:
            continue
        
        non_emp_t = np.fliplr(np.array(np.where(s_[i][...,feat_ind].sum(-1)>0)).T)
        non_emp_p = set([coor2tokind(pos) for pos in non_emp_t])
        wl_t = np.fliplr(np.array(np.where(walkable==1)).T)
        wl_p = set([coor2tokind(pos) for pos in wl_t])
        
        
        weightmap_nosp_mean = np.array([[walkable2map(y[:,i],walkable) for i in range(y.shape[1])] for y in attnWM_nospatial_mean[j][ith_dir]])
        weightmap_nosp_mean  = einops.rearrange(weightmap_nosp_mean , 'head obj height width->head height width obj')
        obj_weight = s_[i:i+1,...,obj_ind]*weightmap_nosp_mean
        ol_obj = deformat((((s_[i:i+1,...,1:16]+s_[i:i+1,...,18:33])>0)*1).sum(-1)>1)
        ol_obj = deformat(s_[i:i+1,:,:,obj_ind])*(ol_obj==1)[...,np.newaxis]*weightmap_nosp_mean
        
        mazeweight_p = AttnMazeComp[j][ith_dir]
        mazeweight_t = np.array([attn_reshape(x, configs)[2:34] for x in mazeweight_p])
        mazeweight_x_obj = s_[i:i+1,:,:,obj_ind] * mazeweight_t[...,np.newaxis]
        
        if dataset=='train':
            if len(wl_p)>1.5*len(non_emp_p):
                emp_p = np.random.choice(list(wl_p.difference(non_emp_p)),len(non_emp_p)//2,replace=False)
                sel_p = np.concatenate((emp_p,list(non_emp_p)))
            else:
                sel_p = wl_p
        elif dataset=='test':
            sel_p = np.array(list(non_emp_p))
        
        patch_attn = []
        obj_attn = []
        # for p in non_emp_p:
        for p in sel_p:
            s_p = s_[i:i+1].copy()
            s_p[...,obj_ind]=0
            crs = tokind2coor(p)
            y_ = np.array(crs)[:,1]-2
            x_ = np.array(crs)[:,0]
            s_p[:,y_,x_,:] = s_[i:i+1,y_,x_,:] 
            
            patch_attn.append(get_attns(model, torch.Tensor(s_p).to('cuda'), a_[:1], softmax=False)[1][0,:,0,p])
            obj_attn.append(np.concatenate([obj_weight[:,y_,x_,:], 
                                            mazeweight_x_obj[:,y_,x_,:], 
                                            ol_obj[:,y_,x_,:],
                                            mazeweight_t[:,y_,x_,np.newaxis]],axis=-1)) # 2 heads, 4 tiles, 91 features
            
        patch_attn = np.array(patch_attn)
        obj_attn = np.array(obj_attn)
        p_attn_samples.append(patch_attn)
        o_attn_samples.append(obj_attn)
        p_attn_ori.append(attn_all[i,2:,sel_p-1])
        s_gen.append(s_[i])
    s_gen = np.stack(s_gen,axis=0)
    with open(f'F:\\pacman results\\eye prediction paper figures\\dspmeanattn_omega_{dataset}.pkl','wb') as f:
        pickle.dump([s_gen,p_attn_ori, p_attn_samples, o_attn_samples],f)
        


# In[] extra info for patch attn fitting
m = '140sess_2layers_focalloss_48d2h_noEmbLN_0768b_fn.pkl'
load_file = os.path.join(model_paths,m)
with open(load_file, 'rb') as file:
    log,state_dict,configs = pickle.load(file)
model = visual2action_3(configs).to('cuda')
model.load_state_dict(state_dict)

i_boardfile=0
game_info, action, inds, observation, _, _, s_, a_ = prepare_data(i_boardfile,game_data_path,'',device=device)

pac_tile = generate_walkable_map(s_)[2:34].astype(int)
walkable = pac_tile.copy()
walkable[13:17,13:15] = 1

junc_labels,junctions = assign_junction_labels(s_)
juncs = np.flipud(np.array(junctions)).T

with open('F:\\pacman results\\eye prediction paper figures\\maze_obj_weightmap_omega20241113.pkl','rb') as f:
    [AttnWeightMap,AttnMazeComp] = pickle.load(f)

patchID = np.repeat(np.repeat(np.arange(0,224).reshape(16,14),2,axis=0),2,axis=1)
patchID = patchID[walkable==1]

p=[]
for i_walk in range(walkable.sum()):
    obj_y, obj_x = np.where(walkable==1)[0][i_walk],np.where(walkable==1)[1][i_walk]
    p.append(coor2tokind((obj_x,obj_y)))
p = np.array(p)

attnWM = []
attnWM_nospatial = []
attnWM_nospatial_mean = []
for j,awm in enumerate(AttnWeightMap):
    attnWM.append(einops.rearrange(([awm[:,:,i,:,p[i]-1] for i in range(len(p))]), 't d f h->d h t f'))
    attnWM_nospatial.append(einops.rearrange(([awm[:,:,i,:,p[i]-1] - AttnMazeComp[j][:,np.newaxis,:,p[i]-1] for i in range(len(p))]), 't d f h->d h t f'))
    tmp = einops.rearrange(([awm[:,:,i,:,p[i]-1] - AttnMazeComp[j][:,np.newaxis,:,p[i]-1] for i in range(len(p))]), 't d f h->d h t f')
    for i_p in np.unique(patchID):
        tmp[:,:,patchID==i_p,:] = tmp[:,:,patchID==i_p,:].mean(2,keepdims=True)
    attnWM_nospatial_mean.append(tmp)

feat_ind = np.concatenate((range(1,17),range(18,34)))
obj_ind = np.concatenate((range(1,16),range(18,33)))

sess = [np.arange(100,112),np.arange(120,122)]
for d, dataset in enumerate(['train','test']):
    game_info, action, inds, observation, _, _, s_, a_ = prepare_concat_data(sess[d], game_data_path, '',del_index=None)
    s_ = deformat(s_)
    attn_all = get_allattn(model, torch.Tensor(s_).to('cuda'), 
                            torch.Tensor(np.ones(s_.shape[0])).to('cuda'),softmax=False)
    # 3
    p_attn_samples=[]
    o_attn_samples=[]
    p_attn_ori=[]
    s_gen=[]
    i_patch = []
    n_obj = []
    pac1 = []
    pac2 = []
    n_overlap=[]
    for i in tqdm(range(s_.shape[0])):
        j,ith_dir = find_dir(s_[i], walkable)
        if ith_dir==-1:
            continue
        
        non_emp_t = np.fliplr(np.array(np.where(s_[i][...,feat_ind].sum(-1)>0)).T)
        non_emp_p = set([coor2tokind(pos) for pos in non_emp_t])
        wl_t = np.fliplr(np.array(np.where(walkable==1)).T)
        wl_p = set([coor2tokind(pos) for pos in wl_t])
        n_o = einops.rearrange(s_[i][...,feat_ind].sum(-1),'(h p1) (w p2)-> (h w) (p1 p2)', p1=2, p2=2).sum(-1)
        pac1_p = einops.rearrange(s_[i][...,14],'(h p1) (w p2)-> (h w) (p1 p2)', p1=2, p2=2).sum(-1)
        pac2_p = einops.rearrange(s_[i][...,29],'(h p1) (w p2)-> (h w) (p1 p2)', p1=2, p2=2).sum(-1)
        n_ovl = einops.rearrange(s_[i][...,feat_ind].sum(-1),'(h p1) (w p2)-> (h w) (p1 p2)', p1=2, p2=2) - 1
        n_ovl[n_ovl<0]=0
        n_ovl = n_ovl.sum(-1)
    
        weightmap_nosp_mean = np.array([[walkable2map(y[:,i],walkable) for i in range(y.shape[1])] for y in attnWM_nospatial_mean[j][ith_dir]])
        weightmap_nosp_mean  = einops.rearrange(weightmap_nosp_mean , 'head obj height width->head height width obj')
        obj_weight = s_[i:i+1,...,obj_ind]*weightmap_nosp_mean
        ol_obj = deformat((((s_[i:i+1,...,1:16]+s_[i:i+1,...,18:33])>0)*1).sum(-1)>1)
        ol_obj = deformat(s_[i:i+1,:,:,obj_ind])*(ol_obj==1)[...,np.newaxis]*weightmap_nosp_mean
        
        mazeweight_p = AttnMazeComp[j][ith_dir]
        mazeweight_t = np.array([attn_reshape(x, configs)[2:34] for x in mazeweight_p])
        mazeweight_x_obj = s_[i:i+1,:,:,obj_ind] * mazeweight_t[...,np.newaxis]
        
        if dataset=='train':
            if len(wl_p)>1.5*len(non_emp_p):
                emp_p = np.random.choice(list(wl_p.difference(non_emp_p)),len(non_emp_p)//2,replace=False)
                sel_p = np.concatenate((emp_p,list(non_emp_p)))
            else:
                sel_p = wl_p
        elif dataset=='test':
            sel_p = np.array(list(non_emp_p))
        
        patch_attn = []
        obj_attn = []
        # for p in non_emp_p:
        for p in sel_p:
            s_p = s_[i:i+1].copy()
            s_p[...,obj_ind]=0
            crs = tokind2coor(p)
            y_ = np.array(crs)[:,1]-2
            x_ = np.array(crs)[:,0]
            s_p[:,y_,x_,:] = s_[i:i+1,y_,x_,:] 
            
            patch_attn.append(get_attns(model, torch.Tensor(s_p).to('cuda'), a_[:1], softmax=False)[1][0,:,0,p])
            obj_attn.append(np.concatenate([obj_weight[:,y_,x_,:], 
                                            mazeweight_x_obj[:,y_,x_,:], 
                                            ol_obj[:,y_,x_,:],
                                            mazeweight_t[:,y_,x_,np.newaxis]],axis=-1)) # 2 heads, 4 tiles, 91 features
            
        patch_attn = np.array(patch_attn)
        obj_attn = np.array(obj_attn)
        p_attn_samples.append(patch_attn)
        o_attn_samples.append(obj_attn)
        p_attn_ori.append(attn_all[i,2:,sel_p-1])
        s_gen.append(s_[i])
        i_patch.append(sel_p-1)
        n_obj.append(n_o[sel_p-1])
        pac1.append(pac1_p[sel_p-1])
        pac2.append(pac2_p[sel_p-1])
        n_overlap.append(n_ovl[sel_p-1])
    s_gen = np.stack(s_gen,axis=0)
    with open(f'F:\\pacman results\\eye prediction paper figures\\dspmeanattn_extra_omega_{dataset}.pkl','wb') as f:
        pickle.dump([s_gen,p_attn_ori, p_attn_samples, o_attn_samples,i_patch,n_obj, n_overlap],f)
# In[]
def linear_model_fitting(dataname,selind):
    n_input = len(selind)
    fms.append([])
    rcc.append([])
    rcco.append([])
    with open(f'F:\\pacman results\\eye prediction paper figures\\{dataname}_omega_train.pkl','rb') as f:
        s_gen,p_attn_ori, p_attn_samples, o_attn_samples = pickle.load(f)
    
    
    p_min = np.array([x.min(0) for x in p_attn_samples]).min(0)
    p_max = np.array([x.max(0) for x in p_attn_samples]).max(0)
    o_min = np.array([[x[:,0,:,:].min(),x[:,1,:,:].min()] for x in o_attn_samples]).min(0)
    o_max = np.array([[x[:,0,:,:].max(),x[:,1,:,:].max()] for x in o_attn_samples]).max(0)
    
    for head in range(2):
        fm = featuremixer(input_size=n_input,layers=0,hidden_size=0).to('cuda')
        optimizer = optim.Adam(fm.parameters(),lr=1e-2)
        
        batchsize=4096
        x = np.concatenate(o_attn_samples,axis=0)[:,head,:,:]
        x = x.mean(1)
        x = x[:,selind]
        x = (x-o_min[head])/(o_max[head]-o_min[head])
        y = np.concatenate(p_attn_samples,axis=0)[:,head]
        y = (y-p_min[head])/(p_max[head]-p_min[head])
        for ep in range(1000):
            for b in range(0, x.shape[0], batchsize):
                X = torch.Tensor(x[b:b+batchsize]).to('cuda')
                Y = torch.Tensor(y[b:b+batchsize]).view(-1,1).to('cuda')
                y_pred,loss = fm(X,Y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
            if ep%200==0:
                print(f'loss={deformat(loss)}')
   
        
        with open(f'F:\\pacman results\\eye prediction paper figures\\{dataname}_omega_test.pkl','rb') as f:
            s_gen,p_attn_ori, p_attn_samples, o_attn_samples = pickle.load(f)
            
        recon_corr_ne = []
        recon_corr_ori_ne = []
        for i in tqdm(range(s_gen.shape[0])):
            X = o_attn_samples[i][:,head,:,:].mean(1)
            X = (X-o_min[head])/(o_max[head]-o_min[head])
            X = torch.Tensor(X).to('cuda')
            X = X[:,selind]
            
            Y = p_attn_samples[i][:,head]
            Y = (Y-p_min[head])/(p_max[head]-p_min[head])
            Y = torch.Tensor(Y).view(-1,1).to('cuda')
            y_pred,loss = fm(X,Y)
            
            y_ori = p_attn_ori[i][:,head]
            
            recon_corr_ne.append(stats.spearmanr(deformat(y_pred),deformat(Y)).statistic)
            recon_corr_ori_ne.append(stats.spearmanr(deformat(y_pred),y_ori).statistic)
        
        fms[-1].append([deformat(fm.layers[0][0].weight.data.T), deformat(fm.layers[0][0].bias.data)])
        rcc[-1].append(np.array(recon_corr_ne))
        rcco[-1].append(np.array(recon_corr_ori_ne))


m = '140sess_2layers_focalloss_48d2h_noEmbLN_0768b_fn.pkl'
load_file = os.path.join(model_paths,m)
with open(load_file, 'rb') as file:
    log,state_dict,configs = pickle.load(file)
model = visual2action_3(configs).to('cuda')
model.load_state_dict(state_dict)


fms = []
rcc = []
rcco = []

datasets = ['rawattn', 'dspattn', 'dspmeanattn']
for i_dataset, dataname in enumerate(datasets):

    # ----------  model 1  -------------------
    print('model 1')
    selind = np.arange(30)
    linear_model_fitting(dataname, selind)
    
    # ----------  model 2  -------------------
    print('model 2')
    selind = np.concatenate((range(30),range(90,91)))
    linear_model_fitting(dataname, selind)
    
    # ----------  model 3  -------------------
    print('model 3')
    selind = np.arange(30,60)
    linear_model_fitting(dataname, selind)
        
        
    # ----------  model 4  -------------------
    print('model 4')
    selind = np.concatenate((range(30,60),range(90,91)))
    linear_model_fitting(dataname, selind)
    
    # In
    # ----------  model 5  -------------------
    print('model 5')
    selind = np.arange(60)
    linear_model_fitting(dataname, selind)
    
    # ----------  model 6  -------------------
    print('model 6')
    selind = np.concatenate((range(60),range(90,91)))
    linear_model_fitting(dataname, selind)
        
    # In
    # ----------  model 7  -------------------
    print('model 7')
    selind = np.arange(91)
    linear_model_fitting(dataname, selind)
    
with open(f'F:\\pacman results\\eye prediction paper figures\\linearmodels_of_PatchAttn_omega.pkl','wb') as f:
    pickle.dump([fms,rcc,rcco,datasets],f)
    


with open(f'F:\\pacman results\\eye prediction paper figures\\linearmodels_of_PatchAttn_omega.pkl','rb') as f:
    [fms,rcc,rcco,datasets] = pickle.load(f)

plt.bar(np.arange(len(rcc))-0.2, np.array(rcc).mean(-1)[:,0],width=0.4)
plt.bar(np.arange(len(rcc))+0.2, np.array(rcc).mean(-1)[:,1],width=0.4)
plt.ylim([0.,1])
plt.show()

plt.bar(np.arange(len(rcco))-0.2, np.array(rcco).mean(-1)[:,0],width=0.4)
plt.bar(np.arange(len(rcco))+0.2, np.array(rcco).mean(-1)[:,1],width=0.4)
plt.ylim([0.,1])
plt.show()

# In[]
class attnmodel(nn.Module):
    def __init__(self):
        super().__init__()
        self.r = nn.Parameter(torch.Tensor([1]).to('cuda'))
        # self.b = nn.Parameter(torch.Tensor([0]).to('cuda'))
        self.r0 = nn.Parameter(torch.Tensor([1]).to('cuda'))
        # self.t0 = nn.Parameter(torch.Tensor([1]).to('cuda'))
        # self.t1 = nn.Parameter(torch.Tensor([1]).to('cuda'))
        self.lossfun = nn.MSELoss()

    def forward(self,x,y,n,weight_decay='power'):
        # ypred = torch.tanh(x[:,0:1]*self.r**n*self.r0+self.t0)*self.t1 + x[:,1:2]
        if weight_decay=='power':
            ypred = x[:,0:1]*self.r**n*self.r0 + x[:,1:2]
        elif weight_decay=='linear':
            ypred = x[:,0:1]*(self.r0-self.r*n) + x[:,1:2]
        loss = self.lossfun(ypred,y)
        # loss = torch.mean((ypred-y)**2)
        return ypred,loss
    
def multilinear_model_fitting(dataname,selind,weight_decay='power'):
    n_input = len(selind)
    model_paras=[]
    rcc = []
    rcco = []
    with open(f'F:\\pacman results\\eye prediction paper figures\\{dataname}_extra_omega_train.pkl','rb') as f:
        [s_gen,p_attn_ori, p_attn_samples, o_attn_samples,i_patch,n_obj, n_overlap] = pickle.load(f)

    for head in range(2):
        fm = attnmodel().to('cuda')
        optimizer = optim.Adam(fm.parameters(),lr=1e-2)
        
        batchsize=4096
        n_ovlp = np.concatenate(n_overlap)
        x = np.concatenate(o_attn_samples,axis=0)[:,head,:,:]
        x = x[:,:,selind]
        x = np.stack((x[:,:,:-1].sum(1).sum(1),x[:,:,-1].mean(1)),axis=1)
        y = np.concatenate(p_attn_samples,axis=0)[:,head]
        for ep in range(1000):
            for b in range(0, x.shape[0], batchsize):
                X = torch.Tensor(x[b:b+batchsize]).to('cuda')
                Y = torch.Tensor(y[b:b+batchsize]).view(-1,1).to('cuda')
                n_ = torch.Tensor(n_ovlp[b:b+batchsize]).view(-1,1).to('cuda')
                y_pred,loss = fm(X,Y,n_,weight_decay=weight_decay)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
            if ep%200==0:
                print(f'loss={deformat(loss)}')
   
        
        with open(f'F:\\pacman results\\eye prediction paper figures\\{dataname}_extra_omega_test.pkl','rb') as f:
            [s_gen,p_attn_ori, p_attn_samples, o_attn_samples,i_patch,n_obj, n_overlap] = pickle.load(f)
            
        recon_corr_ne = []
        recon_corr_ori_ne = []
        for i in tqdm(range(s_gen.shape[0])):
            n_ovlp = np.concatenate(n_overlap)
            # X = o_attn_samples[i][:,head,:,:].mean(1)
            X = o_attn_samples[i][:,head,:,:]
            X = X[:,:,selind]
            # X = (X-o_min[head])/(o_max[head]-o_min[head])
            X = np.stack((X[:,:,:-1].sum(1).sum(1),X[:,:,-1].mean(1)),axis=1)
            X = torch.Tensor(X).to('cuda')
            
            
            Y = p_attn_samples[i][:,head]
            # Y = (Y-p_min[head])/(p_max[head]-p_min[head])
            Y = torch.Tensor(Y).view(-1,1).to('cuda')
            n_ = torch.Tensor(n_overlap[i]).view(-1,1).to('cuda')
            y_pred,loss = fm(X,Y,n_,weight_decay=weight_decay)
            
            y_ori = p_attn_ori[i][:,head]
            
            recon_corr_ne.append(stats.spearmanr(deformat(y_pred),deformat(Y)).statistic)
            recon_corr_ori_ne.append(stats.spearmanr(deformat(y_pred),y_ori).statistic)
        

        model_paras.append([deformat(fm.r0.data), deformat(fm.r.data)])
        rcc.append(np.array(recon_corr_ne))
        rcco.append(np.array(recon_corr_ori_ne))
    return model_paras, rcc, rcco


selind = np.concatenate((range(30),range(90,91)))
dn = 'dspmeanattn'
model_paras, rcc, rcco = multilinear_model_fitting(dn,selind,weight_decay='linear')

# with open(f'F:\\pacman results\\eye prediction paper figures\\multilinearmodel_of_PatchAttn_omega.pkl','wb') as f:
#     pickle.dump([model_paras,rcc,rcco,dn],f)

with open(f'F:\\pacman results\\eye prediction paper figures\\multilinearmodel_of_PatchAttn_omega_linearweightdecay.pkl','wb') as f:
    pickle.dump([model_paras,rcc,rcco,dn],f)
# In[] load attention maps
with open('F:\\pacman results\\eye prediction paper figures\\maze_obj_weightmap_omega20241113.pkl','rb') as f:
    [AttnWeightMap,AttnMazeComp] = pickle.load(f)

juncs = np.flipud(np.array(junctions)).T

with open(f'F:\\pacman results\\eye prediction paper figures\\linearmodels_of_PatchAttn_omega.pkl','rb') as f:
    [fms,rcc,rcco,datasets] = pickle.load(f)

patchID = np.repeat(np.repeat(np.arange(0,224).reshape(16,14),2,axis=0),2,axis=1)
patchID = patchID[walkable==1]
p=[]
for i_walk in range(walkable.sum()):
    obj_y, obj_x = np.where(walkable==1)[0][i_walk],np.where(walkable==1)[1][i_walk]
    p.append(coor2tokind((obj_x,obj_y)))
p = np.array(p)

attnWM = []
attnWM_nospatial = []
attnWM_nospatial_mean = []
for j,awm in enumerate(AttnWeightMap):
    attnWM.append(einops.rearrange(([awm[:,:,i,:,p[i]-1] for i in range(len(p))]), 't d f h->d h t f'))
    attnWM_nospatial.append(einops.rearrange(([awm[:,:,i,:,p[i]-1] - AttnMazeComp[j][:,np.newaxis,:,p[i]-1] for i in range(len(p))]), 't d f h->d h t f'))
    tmp = einops.rearrange(([awm[:,:,i,:,p[i]-1] - AttnMazeComp[j][:,np.newaxis,:,p[i]-1] for i in range(len(p))]), 't d f h->d h t f')
    for i_p in np.unique(patchID):
        tmp[:,:,patchID==i_p,:] = tmp[:,:,patchID==i_p,:].mean(2,keepdims=True)
    attnWM_nospatial_mean.append(tmp)
    

# In[] example weight maps
j=12
d=0
f=1
h=0
plt.figure(figsize=(5,6))
sns.heatmap(walkable2map(attnWM_nospatial_mean[j][d,h,:,f],walkable,fill=np.nan),cbar=False)
plt.show()

# In[] shared pacman-centric map reconstruction
m = '140sess_2layers_focalloss_48d2h_linearLN_0768b_fn.pkl'
load_file = os.path.join(model_paths,m)
with open(load_file, 'rb') as file:
    _,state_dict,configs = pickle.load(file)
model_ln = visual2action_3_linearLN(configs).to('cuda')
model_ln.load_state_dict(state_dict, strict=False)


game_info, action, inds, observation, _, _, s_, a_ = prepare_data(0,game_data_path,'',device=device)
junc_labels,junctions = assign_junction_labels(s_)
pac_tile = generate_walkable_map(s_)[2:34].astype(int)
walkable = pac_tile.copy()
walkable[13:17,13:15] = 1

ker_feat = np.array(attn_ker_feat(model_ln))

lnrA=[[],[]]
oriA=[[],[]]
a_ori = get_allattn(model,s_,a_,softmax=False)
scales = []
for h in range(2):
    for i in range(s_.shape[0]):
        X = s_[i:i+1,...]
        b_attn = attn_baseline(model_ln,X, linearized_model=True)
        f_attn = feat_attn(model_ln,X,linearized_model=True)
        w_attn = [b+f for b,f in zip(b_attn,f_attn)]
        
        lnrA[h].extend(w_attn[h])
        oriA[h].extend(a_ori[i,h])
    lr = LinearRegression()
    lr.fit(np.array(lnrA[h]).reshape(-1,1),oriA[h])
    scales.append(lr.coef_)
scales = np.array(scales).squeeze()
pcs = getchunks(subject='omega',method='fastica', n_cp=32,seqlength=100, walkable=walkable)
_, recon_attnWM_ica, _, recon_AMC_ica = pc_recon_sharedmap(pcs, attnWM_nospatial_mean, configs, AttnMazeComp, walkable=walkable)


with open('F:\\pacman results\\eye prediction paper figures\\access_counts_bycomdir_Omega.pkl','rb') as f:
    access_counts_bycom = pickle.load(f)
access_counts_bycom = access_counts_bycom[:,np.array([0,2,1,3]),...] # dirty hack to match the direction between access counts and attn weight maps
ac = []
for j in range(access_counts_bycom.shape[0]):
    ac.append(access_counts_bycom[j][access_counts_bycom[j].reshape(4,-1).sum(1)!=0][:,:,walkable==1])

recon_attnWM_sr, recon_AMC_sr = multiSR_recon_sharedmap(ac, attnWM_nospatial_mean, configs, AttnMazeComp, walkable=walkable)

edist,ddist,mdist = getdist(s_, walkable)
_, recon_attnWM_edist, _, recon_AMC_edist = dist_recon_sharedmap(edist, attnWM_nospatial_mean, configs, AttnMazeComp,walkable=walkable)
# _, recon_attnWM_ddist, _, recon_AMC_ddist = dist_recon(ddist, attnWM_nospatial_mean, configs, AttnMazeComp,walkable=walkable)
_, recon_attnWM_mdist, _, recon_AMC_mdist = dist_recon_sharedmap(mdist, attnWM_nospatial_mean, configs, AttnMazeComp,walkable=walkable)


def get_allattn_comp(model,s_,a_,softmax=True):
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
            
        al.append([np.array([A[0][:,k,0,1:] for k in range(A[0].shape[1])]),
                      np.array([A[1][:,k,0,1:] for k in range(A[1].shape[1])]),
                  (A[1][:,:,0,:][:,:,np.newaxis,:]@A[0][:,:,:,1:]).squeeze()])
    
    a1 = einops.rearrange(np.concatenate([x[0] for x in al],axis=1),'h n d -> n h d')
    a2 = einops.rearrange(np.concatenate([x[1] for x in al],axis=1),'h n d -> n h d')
    a3 = np.concatenate([x[2] for x in al],axis=0)
    # al = einops.rearrange( np.concatenate(al,axis=2), 'l h n d -> n (l h) d')
    return a1,a2,a3

d_rolloutrecon_shm=[[] for _ in range(3)]
for i_file, fn in enumerate(fns_eye):
    if len(np.where([fn[:19] in x for x in fns_board])[0])==0:
        print(f'{ifile} skipped')
        continue
    i_boardfile = np.where([fn[:19] in x for x in fns_board])[0][0]
    game_info, action, inds, observation, _, _, s_, a_ = prepare_data(i_boardfile,'',game_data_path,device=device)
    with open(eye_data_path+fn, 'rb') as f:
        eyes,df_ind = pickle.load(f)
    eyex,eyey = eyes.T
    wall = np.pad(deformat(s_[0,:,:,0]),((2,2),(0,0)))
    a1,a2,a3 = get_allattn_comp(model,s_,a_,softmax=True)
    reconl2 = recon_l2attn_multilinear(recon_attnWM_ica, recon_AMC_ica, model_paras, s_,a_,model, configs, walkable=walkable,monkey='omega',weight_decrease='linear')
    reconl2 = deformat(torch.Tensor(reconl2).softmax(-1))
    rollout_recon_ica = recon_attn(recon_attnWM_ica, recon_AMC_ica, None, s_,a_, ker_feat, np.array(b_attn), i_model=None, 
                                    walkable=walkable,scale=scales, l2attn_recon=reconl2)
    # d_rolloutrecon_shm[0].append(dist_to_all_patches_onlynonempty(eyex+0.5,eyey-1.5,s_,a_,inds,None,
    #                 configs,wall,n_tiles_eye=3,sub='monkey',df_index=df_ind,metric='score',score=rollout_recon_ica))
    d_rolloutrecon_shm[0].append(dist_to_all_patches_onlynonempty(eyex+0.5,eyey-1.5,s_,a_,inds,None,
                    configs,wall,n_tiles_eye=3,sub='monkey',df_index=df_ind,metric='score',score=(a1+a2+a3).sum(1)))
    
    reconl2 = recon_l2attn_multilinear(recon_attnWM_sr, recon_AMC_sr, model_paras, s_,a_,model, configs, walkable=walkable,monkey='omega')
    reconl2 = deformat(torch.Tensor(reconl2).softmax(-1))
    rollout_recon_sr = recon_attn(recon_attnWM_sr, recon_AMC_sr, None, s_,a_, ker_feat, np.array(b_attn), i_model=None, 
                                    walkable=walkable,scale=scales, l2attn_recon=reconl2)
    d_rolloutrecon_shm[1].append(dist_to_all_patches_onlynonempty(eyex+0.5,eyey-1.5,s_,a_,inds,None,
                    configs,wall,n_tiles_eye=3,sub='monkey',df_index=df_ind,metric='score',score=rollout_recon_sr))
    
    # reconl2 = recon_l2attn_multilinear(attnWM_nospatial_mean, AttnMazeComp, model_paras, s_,a_,model, configs, walkable=walkable,monkey='omega')
    # reconl2 = deformat(torch.Tensor(reconl2).softmax(-1))
    # rollout_recon_orimap = recon_attn(None, None, None, s_,a_, ker_feat, np.array(b_attn), i_model=None, 
    #                                walkable=walkable,scale=scales, l2attn_recon=gtl2)
    # d_rolloutrecon_shm[0].append(dist_to_all_patches_onlynonempty(eyex+0.5,eyey-1.5,s_,a_,inds,None,
    #                 configs,wall,n_tiles_eye=3,sub='monkey',df_index=df_ind,metric='score',score=(a1+a2+a3).sum(1)))
    
    # d_rolloutrecon_shm[1].append(dist_to_all_patches_onlynonempty(eyex+0.5,eyey-1.5,s_,a_,inds,None,
    #                 configs,wall,n_tiles_eye=3,sub='monkey',df_index=df_ind,metric='score',score=rollout_recon_mix))
    
    reconl2 = recon_l2attn_multilinear(recon_attnWM_edist, recon_AMC_edist, model_paras, s_,a_,model, configs, walkable=walkable,monkey='omega')
    reconl2 = deformat(torch.Tensor(reconl2).softmax(-1))
    rollout_recon_edist = recon_attn(recon_attnWM_edist, recon_AMC_edist, None, s_,a_, ker_feat, np.array(b_attn), i_model=None, 
                                    walkable=walkable,scale=scales, l2attn_recon=reconl2)
    d_rolloutrecon_shm[2].append(dist_to_all_patches_onlynonempty(eyex+0.5,eyey-1.5,s_,a_,inds,model,
                    configs,wall,n_tiles_eye=3,sub='monkey',df_index=df_ind,metric='score',score=rollout_recon_edist))
    
    # rollout_recon = recon_attn(recon_attnWM_edist, recon_AMC_ddist, fms, s_,a_, model, configs, ker_r2, i_model=15, )
    # d_rolloutrecon_ms[2].append(dist_to_all_patches_onlynonempty(eyex+0.5,eyey-1.5,s_,a_,inds,model,
    #                 configs,wall,n_tiles_eye=3,sub='monkey',df_index=df_ind,metric='score',score=rollout_recon))


    reconl2 = recon_l2attn_multilinear(recon_attnWM_mdist, recon_AMC_mdist, model_paras, s_,a_,model, configs, walkable=walkable,monkey='omega')
    reconl2 = deformat(torch.Tensor(reconl2).softmax(-1))
    rollout_recon_mdist = recon_attn(recon_attnWM_mdist, recon_AMC_mdist, None, s_,a_, ker_feat, np.array(b_attn), i_model=None, 
                                    walkable=walkable,scale=scales, l2attn_recon=reconl2)
    d_rolloutrecon_shm[1].append(dist_to_all_patches_onlynonempty(eyex+0.5,eyey-1.5,s_,a_,inds,None,
                    configs,wall,n_tiles_eye=3,sub='monkey',df_index=df_ind,metric='score',score=rollout_recon_mdist))
    # d_rolloutrecon_shm[1].append(dist_to_all_patches_onlynonempty(eyex+0.5,eyey-1.5,s_,a_,inds,None,
    #                 configs,wall,n_tiles_eye=3,sub='monkey',df_index=df_ind,metric='score',score=gtl1+gtl2))
    
    # l2attn_recon_ica = recon_l2attn(recon_attnWM_ica, recon_AMC_ica, fms, s_,a_, i_model=15,monkey='omega',walkable=walkable, softmax=False)
    # l2attn_recon_mdist = recon_l2attn(recon_attnWM_mdist, recon_AMC_mdist, fms, s_,a_, i_model=15,monkey='omega',walkable=walkable, softmax=False)
    # l2attn_recon_ica = recon_l2attn(recon_attnWM_ica, recon_AMC_ica, fms, s_,a_, i_model=15,monkey='omega',walkable=walkable, softmax=True)
    # l2attn_recon_mdist = recon_l2attn(recon_attnWM_mdist, recon_AMC_mdist, fms, s_,a_, i_model=15,monkey='omega',walkable=walkable, softmax=True)
    # break
# with open(f'F:\\pacman results\\eye prediction paper figures\\reconstruction_gazepredict_sharedmap_omega.pkl','wb') as f:
#     pickle.dump(d_rolloutrecon_shm,f)
# In[]
for im, d_roll in enumerate(d_rolloutrecon_shm):
    n_obj = np.concatenate([[len(x) for x in y] for y in  d_roll])
    N = np.unique(n_obj)
    dist_by_nobj = [[] for _ in range(len(N))]
    for i in  d_roll:
        for j in i:
            l = len(j)
            dist_by_nobj[np.where(N==l)[0][0]].append(j)
    
    dist_by_nobj = [np.array(x) for x in dist_by_nobj]
    for dbn in dist_by_nobj:
        if dbn.shape[0]>200:
            plt.plot(np.flip(dbn.mean(0)))
            
    distmat = np.nan*np.zeros((np.sum([x.shape[0] for x in dist_by_nobj]), N.max()))
    i=0
    for dbn in dist_by_nobj:
        n_sample = dbn.shape[0]
        distmat[i:i+n_sample,:dbn.shape[1]] = np.fliplr(dbn)
        i+=n_sample
    
    p10 = len(n_obj)*0.1
    cr = np.sum(distmat==distmat,axis=0)>p10
    n_show = np.where(cr)[0][-1]
    # n_show = int(np.percentile(n_obj, 90))
    # plt.plot(np.nanmean(distmat[:,:n_show],axis=0))
    f = plt.figure(figsize=(15,12))
    sem = np.nanstd(distmat[:,:n_show],axis=0)/np.sqrt(np.nansum(distmat[:,:n_show]==distmat[:,:n_show],axis=0)-1)
    plt.fill_between(np.arange(n_show)+1,np.nanmean(distmat[:,:n_show]-sem,axis=0), 
                     np.nanmean(distmat[:,:n_show],axis=0)+sem,alpha=0.2,color=[0.,0.,0.])
    
    plt.plot(np.arange(n_show)+1,np.nanmean(distmat[:,:n_show],axis=0),alpha=0.8,color=[0.,0.,0.],lw=5)
    f.axes[0].tick_params(axis='x', labelsize=60) 
    f.axes[0].tick_params(axis='y', labelsize=60) 
    plt.show()
    
    print(stats.spearmanr(np.arange(n_show), np.nanmean(distmat[:,:n_show],axis=0)))


# In[]
c = []
for j in tqdm(range(34)):
    tmp=[[],[]]
    for h in range(2):
        for d in range(attnWM_nospatial_mean[j].shape[0]):
            wm_304 = attnWM_nospatial_mean[j][d,h,...]
            latent_map, map_w,map_b = bilinear_solver(wm_304)
            
            tmp[h].append(np.corrcoef(latent_map.squeeze(), recon_attnWM_edist[j][d,h,...,0])[0,1])
    c.append(np.array(tmp))

plt.hist(np.concatenate([np.abs(x[0,:]) for x in c]));plt.show()
plt.hist(np.concatenate([np.abs(x[1,:]) for x in c]));plt.show()

mean_c = [np.abs(x).mean(0) for x in c]

# In[] map correlation vs map norm
corr = [[],[]]
norm = [[],[]]
for h in range(2):
    for j in tqdm(range(34)):
        for d in range(attnWM_nospatial_mean[j].shape[0]):
            # corr[h].append(np.corrcoef(attnWM_nospatial_mean[j][d,h,...].T))
            
            corr[h].append(np.corrcoef(np.concatenate((attnWM_nospatial_mean[j][d,h,...].T,attn_reshape(AttnMazeComp[j][d,h],configs)[2:34][walkable==1].reshape(1,-1)))))
            norm[h].append(np.linalg.norm(attnWM_nospatial_mean[j][d,h,...], axis=0))
            
    
    f = plt.figure(figsize=[8,6])
    sns.heatmap(np.array(corr[h]).mean(0), vmin=-1,vmax=1, cmap="coolwarm")

    clr=[.4,.0,.4]
    ax2 = f.axes[0].twinx()
    ax2.plot(np.arange(30)+0.5,np.array(norm[h]).mean(0),color=clr)
    ax2.tick_params(axis='y', labelcolor=clr,color=clr)
    ax2.spines['right'].set_color(np.array(clr))

corr = []
norm = []
for j in tqdm(range(34)):
    for d in range(attnWM_nospatial_mean[j].shape[0]):
        corr.append(np.corrcoef(np.concatenate((attnWM_nospatial_mean[j][d,0,...],attnWM_nospatial_mean[j][d,1,...]),axis=1).T))
        norm.append(np.linalg.norm(np.concatenate((attnWM_nospatial_mean[j][d,0,...],attnWM_nospatial_mean[j][d,1,...]),axis=1), axis=0))

f = plt.figure(figsize=[8,6])
sns.heatmap(np.array(corr).mean(0), vmin=-1,vmax=1, cmap="coolwarm")

# In[]
from matplotlib.patches import Ellipse
from scipy.stats import chi2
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

from scipy.stats import multivariate_normal
with open(f'F:\\pacman results\\eye prediction paper figures\\dspmeanattn_extra_omega_train.pkl','rb') as f:
    [s_gen,p_attn_ori, p_attn_samples, o_attn_samples,i_patch,n_obj, n_overlap] = pickle.load(f)

dotnum = 100
for head in range(2):
    selind = np.concatenate((range(30),range(90,91)))
    x = np.concatenate(o_attn_samples,axis=0)[:,head,:,:][:,:,selind]
    y = np.concatenate(p_attn_samples,axis=0)[:,head]
    
    n_ovlp = np.concatenate(n_overlap)
    clr = ['#c1372d','#70b36a','#f58249','#3f63ac','#e6b340','#94519c','#202020']
    clrl = ['#b1271d','#60a35a','#e57239','#2f539c','#d6a330','#84418c','#101010']
    
    
    f = plt.figure(figsize=[6,6])
    plt.axvline(x=0, linestyle=':',color=[.5,.5,.5],linewidth=3)
    plt.axhline(y=0, linestyle=':',color=[.5,.5,.5],linewidth=3)
    for i in range(5,-1,-1):
        idx = n_ovlp==i
        plt.scatter((x[:,:,:-1].sum(1).sum(1)+x[:,:,-1].mean(1))[idx][:dotnum], y[idx][:dotnum],s=18,alpha=0.6,color=clr[i],label=i)
        
        data = np.array([(x[:,:,:-1].sum(1).sum(1)+x[:,:,-1].mean(1))[idx], y[idx]]).T
        mean_estimated = data.mean(0)
        cov_estimated = np.cov(data, rowvar=False)
        rv_estimated = multivariate_normal(mean_estimated, cov_estimated)
        
        d1,d2 = np.linspace(data[:,0][:dotnum].min()+2, data[:,0][:dotnum].max()+2, 100), np.linspace(data[:,1][:dotnum].min()+2, data[:,1][:dotnum].max()+2, 100)
        X, Y = np.meshgrid(d1,d2)

        plot_gaussian_contour(mean_estimated, cov_estimated, n_sigma=1.5,color=clrl[i])
        
        eigenvalues, eigenvectors = np.linalg.eigh(cov_estimated)
        major_axis_vector = eigenvectors[:, np.argmax(eigenvalues)]
        major_axis_length = 3 * np.sqrt(eigenvalues[np.argmax(eigenvalues)])
        endp = mean_estimated + major_axis_vector*major_axis_length
        startp = mean_estimated - major_axis_vector*major_axis_length
        plt.plot([startp[0],endp[0]],[startp[1],endp[1]],color=clr[i],linewidth=3,linestyle='--')


    f.axes[0].tick_params(axis='x', labelsize=20)
    f.axes[0].tick_params(axis='y', labelsize=20)
    plt.legend()
    
    plt.show()

# In[] shared map recon (no map decomposition)
with open(f'F:\\pacman results\\eye prediction paper figures\\multilinearmodel_of_PatchAttn_omega.pkl','rb') as f:
    [model_paras,rcc,rcco,dn] = pickle.load(f)  
# with open(f'F:\\pacman results\\eye prediction paper figures\\multilinearmodel_of_PatchAttn_omega_linearweightdecay.pkl','rb') as f:
#     [model_paras,rcc,rcco,dn] = pickle.load(f)

# recon_sharemapWM = []
# W_feat = []
# B_feat = []
# for j in tqdm(range(34)):
#     Rawm = np.zeros(attnWM_nospatial_mean[j].shape)
#     tmpw = []
#     tmpb = []
#     for h in range(2):
#         tmpw.append([])
#         tmpb.append([])
#         for d in range(attnWM_nospatial_mean[j].shape[0]):
#             wm_304 = attnWM_nospatial_mean[j][d,h,...]
#             latent_map, map_w,map_b = bilinear_solver(wm_304)
#             tmpw[-1].append(map_w)
#             tmpb[-1].append(map_b)
#             for feat in range(30):
#                 Rawm[d,h,:,feat] = latent_map.squeeze()*map_w[feat]+map_b[feat]
#     W_feat.append(np.array(tmpw))
#     B_feat.append(np.array(tmpb))    
#     recon_sharemapWM.append(Rawm)

# with open(f'F:\\pacman results\\eye prediction paper figures\\latentmaps_omega.pkl','wb') as f:
#     pickle.dump([recon_sharemapWM, W_feat, B_feat], f)

with open(f'F:\\pacman results\\eye prediction paper figures\\latentmaps_omega.pkl','rb') as f:
    [recon_sharemapWM, W_feat, B_feat] = pickle.load(f)

Wcat = np.concatenate(W_feat,axis=1)

m = '140sess_2layers_focalloss_48d2h_linearLN_0768b_fn.pkl'
load_file = os.path.join(model_paths,m)
with open(load_file, 'rb') as file:
    _,state_dict,configs = pickle.load(file)
model_ln = visual2action_3_linearLN(configs).to('cuda')
model_ln.load_state_dict(state_dict, strict=False)


game_info, action, inds, observation, _, _, s_, a_ = prepare_data(0,game_data_path,'',device=device)
junc_labels,junctions = assign_junction_labels(s_)
pac_tile = generate_walkable_map(s_)[2:34].astype(int)
walkable = pac_tile.copy()
walkable[13:17,13:15] = 1

ker_feat = np.array(attn_ker_feat(model_ln))

lnrA=[[],[]]
oriA=[[],[]]
a_ori = get_allattn(model,s_,a_,softmax=False)
scales = []
for h in range(2):
    for i in range(s_.shape[0]):
        X = s_[i:i+1,...]
        b_attn = attn_baseline(model_ln,X, linearized_model=True)
        f_attn = feat_attn(model_ln,X,linearized_model=True)
        w_attn = [b+f for b,f in zip(b_attn,f_attn)]
        
        lnrA[h].extend(w_attn[h])
        oriA[h].extend(a_ori[i,h])
    lr = LinearRegression()
    lr.fit(np.array(lnrA[h]).reshape(-1,1),oriA[h])
    scales.append(lr.coef_)
scales = np.array(scales).squeeze()

d_rolloutrecon_smo=[[] for _ in range(1)]
for i_file, fn in enumerate(fns_eye):
    if len(np.where([fn[:19] in x for x in fns_board])[0])==0:
        print(f'{ifile} skipped')
        continue
    i_boardfile = np.where([fn[:19] in x for x in fns_board])[0][0]
    game_info, action, inds, observation, _, _, s_, a_ = prepare_data(i_boardfile,'',game_data_path,device=device)
    with open(eye_data_path+fn, 'rb') as f:
        eyes,df_ind = pickle.load(f)
    eyex,eyey = eyes.T
  
    wall = np.pad(deformat(s_[0,:,:,0]),((2,2),(0,0)))

    reconl2 = recon_l2attn_multilinear( recon_sharemapWM, AttnMazeComp, model_paras, s_,a_,model, configs, walkable=walkable,monkey='omega')
    reconl2 = deformat(torch.Tensor(reconl2).softmax(-1))
    rollout_recon = recon_attn([], [], None, s_,a_, ker_feat, np.array(b_attn), i_model=None, 
                                    walkable=walkable,scale=scales, l2attn_recon=reconl2)
    d_rolloutrecon_smo[0].append(dist_to_all_patches_onlynonempty(eyex+0.5,eyey-1.5,s_,a_,inds,None,
                    configs,wall,n_tiles_eye=3,sub='monkey',df_index=df_ind,metric='score',score=rollout_recon))

for im, d_roll in enumerate(d_rolloutrecon_smo):
    n_obj = np.concatenate([[len(x) for x in y] for y in  d_roll])
    N = np.unique(n_obj)
    dist_by_nobj = [[] for _ in range(len(N))]
    for i in  d_roll:
        for j in i:
            l = len(j)
            dist_by_nobj[np.where(N==l)[0][0]].append(j)
    
    dist_by_nobj = [np.array(x) for x in dist_by_nobj]
    for dbn in dist_by_nobj:
        if dbn.shape[0]>200:
            plt.plot(np.flip(dbn.mean(0)))
            
    distmat = np.nan*np.zeros((np.sum([x.shape[0] for x in dist_by_nobj]), N.max()))
    i=0
    for dbn in dist_by_nobj:
        n_sample = dbn.shape[0]
        distmat[i:i+n_sample,:dbn.shape[1]] = np.fliplr(dbn)
        i+=n_sample
    
    p10 = len(n_obj)*0.1
    cr = np.sum(distmat==distmat,axis=0)>p10
    n_show = np.where(cr)[0][-1]
    # n_show = int(np.percentile(n_obj, 90))
    # plt.plot(np.nanmean(distmat[:,:n_show],axis=0))
    f = plt.figure(figsize=(15,12))
    sem = np.nanstd(distmat[:,:n_show],axis=0)/np.sqrt(np.nansum(distmat[:,:n_show]==distmat[:,:n_show],axis=0)-1)
    plt.fill_between(np.arange(n_show)+1,np.nanmean(distmat[:,:n_show]-sem,axis=0), 
                     np.nanmean(distmat[:,:n_show],axis=0)+sem,alpha=0.2,color=[0.,0.,0.])
    
    plt.plot(np.arange(n_show)+1,np.nanmean(distmat[:,:n_show],axis=0),alpha=0.8,color=[0.,0.,0.],lw=5)
    f.axes[0].tick_params(axis='x', labelsize=60)
    f.axes[0].tick_params(axis='y', labelsize=60)
    plt.show()
    
    # print(np.nanmean(distmat[:,:n_show],axis=0).min())
    print(stats.spearmanr(np.arange(n_show), np.nanmean(distmat[:,:n_show],axis=0)))

delta_gazeProb = np.concatenate([[x[-1]-x[0] for x in y] for y in d_rolloutrecon_smo[0]]).mean()
print(delta_gazeProb)
# In[] shared map recon cross correlation
with open(f'F:\\pacman results\\eye prediction paper figures\\multilinearmodel_of_PatchAttn_omega.pkl','rb') as f:
    [model_paras,rcc,rcco,dn] = pickle.load(f)

with open(f'F:\\pacman results\\eye prediction paper figures\\latentmaps_omega.pkl','rb') as f:
    [recon_sharemapWM, W_feat, B_feat] = pickle.load(f)

Wcat = np.concatenate(W_feat,axis=1)

m = '140sess_2layers_focalloss_48d2h_linearLN_0768b_fn.pkl'
load_file = os.path.join(model_paths,m)
with open(load_file, 'rb') as file:
    _,state_dict,configs = pickle.load(file)
model_ln = visual2action_3_linearLN(configs).to('cuda')
model_ln.load_state_dict(state_dict, strict=False)

game_info, action, inds, observation, _, _, s_, a_ = prepare_data(0,game_data_path,'',device=device)
junc_labels,junctions = assign_junction_labels(s_)
pac_tile = generate_walkable_map(s_)[2:34].astype(int)
walkable = pac_tile.copy()
walkable[13:17,13:15] = 1

ker_feat = np.array(attn_ker_feat(model_ln))

lnrA=[[],[]]
oriA=[[],[]]
a_ori = get_allattn(model,s_,a_,softmax=False)
scales = []
for h in range(2):
    for i in range(s_.shape[0]):
        X = s_[i:i+1,...]
        b_attn = attn_baseline(model_ln,X, linearized_model=True)
        f_attn = feat_attn(model_ln,X,linearized_model=True)
        w_attn = [b+f for b,f in zip(b_attn,f_attn)]
        
        lnrA[h].extend(w_attn[h])
        oriA[h].extend(a_ori[i,h])
    lr = LinearRegression()
    lr.fit(np.array(lnrA[h]).reshape(-1,1),oriA[h])
    scales.append(lr.coef_)
scales = np.array(scales).squeeze()

corr_recon=[]
for i_file, fn in enumerate(fns_eye):
    if len(np.where([fn[:19] in x for x in fns_board])[0])==0:
        print(f'{ifile} skipped')
        continue
    i_boardfile = np.where([fn[:19] in x for x in fns_board])[0][0]
    game_info, action, inds, observation, _, _, s_, a_ = prepare_data(i_boardfile,'',game_data_path,device=device)
    with open(eye_data_path+fn, 'rb') as f:
        eyes,df_ind = pickle.load(f)
    eyex,eyey = eyes.T

    wall = np.pad(deformat(s_[0,:,:,0]),((2,2),(0,0)))

    reconl2 = recon_l2attn_multilinear( recon_sharemapWM, AttnMazeComp, model_paras, s_,a_,model, configs, walkable=walkable,monkey='omega')
    reconl2 = deformat(torch.Tensor(reconl2).softmax(-1))
    rollout_recon = recon_attn([], [], None, s_,a_, ker_feat, np.array(b_attn), i_model=None, 
                                    walkable=walkable,scale=scales, l2attn_recon=reconl2)
    
    corr_recon.append(heatmap_correlation(eyex+0.5,eyey-1.5,s_,a_,inds,model,configs,wall,n_tiles_eye=3,
                                sub='monkey',df_index=df_ind,kernel_size=None,corr_ker=4,
                                label='groundtruth',metric='score',score=rollout_recon,control=True))

crss_corr_recon = np.array([np.concatenate([np.array(x[i]) for x in corr_recon]) for i in range(3)])

f = plt.figure(figsize=(8,12))
plt.bar(np.arange(3),crss_corr_recon.mean(1),color=[.2,.5,.5])
plt.bar(np.arange(1,2),crss_corr_recon.mean(1)[1],color=[.9,.75,.75])
plt.bar(np.arange(2,3),crss_corr_recon.mean(1)[2],color=[.9,.65,.65])
plt.errorbar(np.arange(3), crss_corr_recon.mean(1),crss_corr_recon.std(1)/np.sqrt(crss_corr_recon.shape[1]-1),
             linestyle='',color='black',linewidth=10,mec=[1,0,0],mew=100)
f.axes[0].tick_params(axis='x', labelsize=40) 
f.axes[0].tick_params(axis='y', labelsize=40) 
f.axes[0].set_xticks([0,1,2])
f.axes[0].set_yticks([0,.2,.4,.6])
plt.show()

# In[]  extra info - linearized model training

m = '140sess_2layers_focalloss_48d2h_linearLN_0768b_fn.pkl'
load_file = os.path.join(model_paths,m)
with open(load_file, 'rb') as file:
    log,state_dict,configs = pickle.load(file)
model_ln = visual2action_3_linearLN(configs).to('cuda')
model_ln.load_state_dict(state_dict, strict=False)
plt.plot(np.array(log.train_loss).mean(1))
plt.plot(log.test_loss)
plt.show()

# In[]  extra info - maze comp
X = s_[100:101,...]
b_attn = attn_baseline(model_ln,X)
f_attn = feat_attn(model_ln,X)
w_attn = [b+f for b,f in zip(b_attn,f_attn)]

# visualize baseline attention
walls_state = deformat(s_[0].clone())
walls_state[...,1:17]=0
walls_state[...,18:]=0

x,y = np.meshgrid(range(28),range(32))
y0,x0 = np.where(walls_state[:,:,0]==1)
for h in range(2):
    fig, ax = plt.subplots(figsize=(10,16))
    ax.set_aspect('equal', adjustable='box') 
    z = attn_reshape(b_attn[h], configs)[2:34,:]
    ax.scatter(x.ravel(),y.ravel(), marker='s',s=352,c=z.ravel(), cmap='coolwarm')
    ax.invert_yaxis()
    plt.scatter(x0,y0,marker='s',s=352,facecolors=[0,0,0,0],edgecolors=[.1,.1,.2,1],linewidths=2)
    print(b_attn[h].min(),b_attn[h].max())
    plt.show()
    
# In[] l2 alternative models

class attnmodel(nn.Module):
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
            x = torch.stack((X[:,:,:-1].sum(1).max(1)[0],X[:,:,-1].mean(1)),dim=1)
            ypred = x[:,0:1]*(self.r0) + x[:,1:2]            
        elif self.model==5:
            x = torch.concat((X[:,:,:-1].sum(1),X[:,:,-1].mean(1,keepdims=True)),dim=1)
            ypred = (x[:,:-1]*self.r).sum(1,keepdims=True) + x[:,1:2]
        elif self.model==6:
            x = torch.stack((X[:,:,:-1].sum(1).sum(1),X[:,:,-1].mean(1)),dim=1)
            ypred = x[:,:1]*self.r0 + x[:,1:2]
        elif self.model==7:
            x = torch.concat((X[:,:,:-1].sum(1),X[:,:,-1].mean(1,keepdims=True)),dim=1)
            ypred = (x[:,:-1]*((x[:,:-1]!=0)*self.rs).softmax(-1)).sum(1,keepdims=True) + x[:,1:2]

            
        loss = self.lossfun(ypred,y)
        return ypred,loss
    
def multilinear_model_fitting(dataname,selind,model=0):
    n_input = len(selind)
    model_paras=[]
    rcc = []
    rcco = []
    with open(f'F:\\pacman results\\eye prediction paper figures\\{dataname}_extra_omega_train.pkl','rb') as f:
        [s_gen,p_attn_ori, p_attn_samples, o_attn_samples,i_patch,n_obj, n_overlap] = pickle.load(f)

    for head in range(2):
        fm = attnmodel(model=model).to('cuda')
        optimizer = optim.Adam(fm.parameters(),lr=1e-2)
        
        batchsize=4096
        n_ovlp = np.concatenate(n_overlap)
        x = np.concatenate(o_attn_samples,axis=0)[:,head,:,:]
        x = x[:,:,selind]
        y = np.concatenate(p_attn_samples,axis=0)[:,head]
        for ep in tqdm(range(1000)):
            for b in range(0, x.shape[0], batchsize):
                X = torch.Tensor(x[b:b+batchsize]).to('cuda')
                
                # print(X.shape)
                Y = torch.Tensor(y[b:b+batchsize]).view(-1,1).to('cuda')
                n_ = torch.Tensor(n_ovlp[b:b+batchsize]).view(-1,1).to('cuda')
                y_pred,loss = fm(X,Y,n_)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
            if ep%200==0:
                print(f'loss={deformat(loss)}')
   
        
        with open(f'F:\\pacman results\\eye prediction paper figures\\{dataname}_extra_omega_test.pkl','rb') as f:
            [s_gen,p_attn_ori, p_attn_samples, o_attn_samples,i_patch,n_obj, n_overlap] = pickle.load(f)
            
        recon_corr_ne = []
        recon_corr_ori_ne = []
        for i in tqdm(range(s_gen.shape[0])):
            n_ovlp = np.concatenate(n_overlap)
            X = o_attn_samples[i][:,head,:,:]
            X = X[:,:,selind]
            X = torch.Tensor(X).to('cuda')
            
            
            Y = p_attn_samples[i][:,head]
            Y = torch.Tensor(Y).view(-1,1).to('cuda')
            n_ = torch.Tensor(n_overlap[i]).view(-1,1).to('cuda')
            y_pred,loss = fm(X,Y,n_)
            
            y_ori = p_attn_ori[i][:,head]
            
            recon_corr_ne.append(stats.spearmanr(deformat(y_pred),deformat(Y)).statistic)
            recon_corr_ori_ne.append(stats.spearmanr(deformat(y_pred),y_ori).statistic)
        

        model_paras.append([deformat(x.data) for x in list(fm.parameters())])
        rcc.append(np.array(recon_corr_ne))
        rcco.append(np.array(recon_corr_ori_ne))
    return model_paras, rcc, rcco

# In[] extra info - alternative patch models

selind = np.concatenate((range(30),range(90,91)))
dn = 'dspmeanattn'
mPARs,RCCo,RCC=[],[],[]
for i_model in range(1,8):
    model_paras, rcc, rcco = multilinear_model_fitting(dn,selind,model=i_model)
    RCCo.append(np.array(rcco))
    RCC.append(np.array(rcc))
    mPARs.append(model_paras)
RCC = np.array(RCC)
RCCo = np.array(RCCo)
with open('F:\\pacman results\\eye prediction paper figures\\alternative_patchattnmodels_omega.pkl','wb') as f:
    pickle.dump([mPARs,RCC,RCCo],f)
modelorder=np.array([6,4,1,2,3,5,7])-1
plt.bar(np.arange(RCCo.shape[0])+1,RCCo.mean(-1).mean(-1)[modelorder],width=0.8)
plt.errorbar(np.arange(RCCo.shape[0])+1,RCCo.mean(-1).mean(-1)[modelorder],[x.ravel().std()/np.sqrt(2*442-1) for x in RCCo[modelorder]],linestyle='',color=[0,0,0])
plt.show()    

# In[] slope models
with open(f'F:\\pacman results\\eye prediction paper figures\\dspmeanattn_extra_omega_train.pkl','rb') as f:
    [s_gen,p_attn_ori, p_attn_samples, o_attn_samples,i_patch,n_obj, n_overlap] = pickle.load(f)


modelorder=np.array([6,1,2,3])-1
for head in range(2):
    selind = np.concatenate((range(30),range(90,91)))
    x = np.concatenate(o_attn_samples,axis=0)[:,head,:,:][:,:,selind]
    y = np.concatenate(p_attn_samples,axis=0)[:,head]
    
    n_ovlp = np.concatenate(n_overlap)
    slopes = []
    for i in range(5,-1,-1):
        idx = n_ovlp==i

        data = np.array([(x[:,:,:-1].sum(1).sum(1)+x[:,:,-1].mean(1))[idx], y[idx]]).T
        mean_estimated = data.mean(0)
        cov_estimated = np.cov(data, rowvar=False)
        
        eigenvalues, eigenvectors = np.linalg.eigh(cov_estimated)
        major_axis_vector = eigenvectors[:, np.argmax(eigenvalues)]
        slopes.append(major_axis_vector[1]/major_axis_vector[0])
    n_ = np.arange(5,-1,-1)
    plt.figure(figsize=[4,7])
    plt.plot(n_, slopes,marker='o',markersize=16,linewidth=4)
    plt.plot(n_, mPARs[0][head][0]**n_*mPARs[0][head][1],marker='o',markersize=16,linewidth=4)
    plt.plot(n_, mPARs[1][head][1]-mPARs[1][head][0]*n_,marker='o',markersize=16,linewidth=4)
    plt.plot(n_, mPARs[2][head][0][n_],marker='o',markersize=16,linewidth=4)
    plt.plot(n_, mPARs[5][head]*len(n_),marker='o',markersize=16,linewidth=4)
    plt.show()
# In[] extra info - map correlation vs map norm
corr = [[],[]]
norm = [[],[]]
for h in range(2):
    for j in tqdm(range(34)):
        for d in range(attnWM_nospatial_mean[j].shape[0]):
            corr[h].append(np.corrcoef(np.concatenate((attnWM_nospatial_mean[j][d,h,...].T,attn_reshape(AttnMazeComp[j][d,h],configs)[2:34][walkable==1].reshape(1,-1)))))
            norm[h].append(np.linalg.norm(attnWM_nospatial_mean[j][d,h,...], axis=0))
            
c = np.array(corr)
n = np.array(norm)

for h in range(2):
    plt.figure(figsize=[5,5])
    plt.scatter(c[h,:,:-1,:-1].mean(-1).ravel(), n[h,:,:].ravel(),s=28,alpha=0.07,marker='o',color=[0,0,0])
    plt.show()

corr = []
norm = []
for j in tqdm(range(34)):
    for d in range(attnWM_nospatial_mean[j].shape[0]):
        corr.append(np.corrcoef(np.concatenate((attnWM_nospatial_mean[j][d,0,...],attnWM_nospatial_mean[j][d,1,...]),axis=1).T))
        norm.append(np.linalg.norm(np.concatenate((attnWM_nospatial_mean[j][d,0,...],attnWM_nospatial_mean[j][d,1,...]),axis=1), axis=0))

f = plt.figure(figsize=[8,6])
sns.heatmap(np.array(corr).mean(0), vmin=-1,vmax=1, cmap="coolwarm")

plt.show()
# In[] map scaling factor vs reward
with open(f'F:\\pacman results\\eye prediction paper figures\\latentmaps_omega.pkl','rb') as f:
    [recon_sharemapWM, W_feat, B_feat] = pickle.load(f)

Wcat = np.concatenate(W_feat,axis=1).squeeze()
sort_by_value=np.array([9,10,13,14,12,16,2,5,3,8,11,15,7,4,6])-2
actual_value = [2,3,4,5,8,8,8,12,17]
for h in range(2):
    f = plt.figure(figsize=[10,4])
    plt.plot(np.abs(Wcat[h,:,:]).mean(0)[sort_by_value],linewidth=5,color=[.7,.340,.340])
    plt.plot(np.abs(Wcat[h,:,:]).mean(0)[sort_by_value+15],linewidth=5,color=[.8,.640,.4])
    # plt.bar(np.arange(7,16),actual_value)
    plt.xticks(range(16))
    plt.tick_params(axis='y',labelsize=20)
    
    ax2 = f.axes[0].twinx()
    # ax2.bar(sort_by_value[np.arange(6,15)], actual_value,lw=3,alpha=0.7,color=color)
    ax2.bar(np.arange(6,15), actual_value,lw=3,alpha=0.7,color='#659880')
    ax2.tick_params(axis='y', labelcolor='#659880',color='#659880')
    plt.yticks([0,8,16])
    ax2.set_ylim([0. , 17])
    ax2.spines['right'].set_color('#659880')
    ax2.tick_params(axis='y',labelsize=20)
    
    f.axes[0].spines['top'].set_visible(False)
    ax2.spines['top'].set_visible(False)
    f.axes[0].spines['right'].set_visible(False)
    
    plt.show()
# In[] example shared map
with open(f'F:\\pacman results\\eye prediction paper figures\\latentmaps_omega.pkl','rb') as f:
    [recon_sharemapWM, W_feat, B_feat] = pickle.load(f)

for j in [10,20,33]:
    d=2
    for h in range(2):
        for f in [0,1,2,4,7,9,11,15,16,17,19,22,24,26]:
            plt.figure(figsize=(5,6))
            sns.heatmap(walkable2map(attnWM_nospatial_mean[j][d,h,:,f],walkable,fill=np.nan),cbar=False)
            plt.title(f'J{j:02}D{d}H{h}F{f:02}')
            plt.show()


        plt.figure(figsize=(5,6))
        sns.heatmap(walkable2map(recon_sharemapWM[j][d,h,:,f],walkable,fill=np.nan),cbar=False)
        plt.show()
# In[] latent map models - heuristics 
j = 10
d = 2

# dist models
edist,ddist,mdist = getdist(s_, walkable)

plt.figure(figsize=(5,6))
sns.heatmap(walkable2map(1-edist[j],walkable,fill=np.nan),cbar=False)
plt.show()
plt.figure(figsize=(5,6))
sns.heatmap(walkable2map(1-ddist[j],walkable,fill=np.nan),cbar=False)
plt.show()
plt.figure(figsize=(5,6))
sns.heatmap(walkable2map(1-mdist[j],walkable,fill=np.nan),cbar=False)
plt.show()

# SR model
datapath = 'F:\\Omega_dataset\\results\\'
data_all = []
date = [x for x in os.listdir(datapath)]

# access_counts_bycom = count_access_bycomingdir(datapath, date, junctions,monkey='omega')
# with open('F:\\pacman results\\eye prediction paper figures\\access_counts_bycomdir_Omega.pkl','wb') as f:
#     pickle.dump(access_counts_bycom,f)
    
with open('F:\\pacman results\\eye prediction paper figures\\access_counts_bycomdir_Omega.pkl','rb') as f:
    access_counts_bycom = pickle.load(f)
access_counts_bycom = access_counts_bycom[:,np.array([0,2,1,3]),...] # dirty hack to match the direction between access counts and attn weight maps
ac = []
for j in range(access_counts_bycom.shape[0]):
    ac.append(access_counts_bycom[j][access_counts_bycom[j].reshape(4,-1).sum(1)!=0][:,:,walkable==1])

for t in range(10):
    plt.figure(figsize=(5,6))
    sns.heatmap(walkable2map(ac[j][d,t,:]/ac[j][d,t,:].sum(),walkable,fill=np.nan),cbar=False,vmin=0, vmax=1,cmap="viridis")
    plt.show()
    

# In[] latent map models - example
j = 10
d = 2
m = '140sess_2layers_focalloss_48d2h_noEmbLN_0768b_fn.pkl'
load_file = os.path.join(model_paths,m)
with open(load_file, 'rb') as file:
    log,state_dict,configs = pickle.load(file)
model = visual2action_3(configs).to('cuda')
model.load_state_dict(state_dict)

# chunk model
n=32
pcs = getchunks(subject='omega',method='fastica', n_cp=n,seqlength=100, walkable=walkable)
lnm_weights, recon_attnWM, lnm_weights_sp, recon_AMC = pc_recon_sharedmap(pcs, attnWM_nospatial_mean, configs, AttnMazeComp, walkable=walkable)

f=1
h=0
plt.figure(figsize=(5,6))
sns.heatmap(walkable2map(recon_attnWM[j][d,h,:,f],walkable,fill=np.nan),cbar=False)
plt.show()
# In[] dist model performance
corrs4  = []
edist,ddist,mdist = getdist(s_, walkable)
lnm_weights, recon_attnWM, lnm_weights_sp, recon_AMC = dist_recon_sharedmap(edist, attnWM_nospatial_mean, configs, AttnMazeComp,walkable=walkable)
rcst_corr = recon_accuracy(recon_attnWM, recon_AMC, fms, s_,a_,model, configs,  i_model=15, walkable=walkable,monkey='omega')
corrs4.append(rcst_corr.mean(0))
lnm_weights, recon_attnWM, lnm_weights_sp, recon_AMC = dist_recon_sharedmap(ddist, attnWM_nospatial_mean, configs, AttnMazeComp,walkable=walkable)
rcst_corr = recon_accuracy(recon_attnWM, recon_AMC, fms, s_,a_,model, configs,  i_model=15, walkable=walkable,monkey='omega' )
corrs4.append(rcst_corr.mean(0))
lnm_weights, recon_attnWM, lnm_weights_sp, recon_AMC = dist_recon_sharedmap(mdist, attnWM_nospatial_mean, configs, AttnMazeComp,walkable=walkable)
rcst_corr = recon_accuracy(recon_attnWM, recon_AMC, fms, s_ ,a_,model, configs,  i_model=15,walkable=walkable, monkey='omega')
corrs4.append(rcst_corr.mean(0))
corrs4 = np.array(corrs4)

corrs4_shuf  = []
eshuf,dshuf,mshuf = edist[np.random.permutation(edist.shape[0])],ddist[np.random.permutation(edist.shape[0])],mdist[np.random.permutation(edist.shape[0])]
lnm_weights, recon_attnWM, lnm_weights_sp, recon_AMC = dist_recon_sharedmap(eshuf, attnWM_nospatial_mean, configs, AttnMazeComp,walkable=walkable)
rcst_corr = recon_accuracy(recon_attnWM, recon_AMC, fms, s_,a_,model, configs,  i_model=15, walkable=walkable,monkey='omega')
corrs4_shuf.append(rcst_corr.mean(0))
lnm_weights, recon_attnWM, lnm_weights_sp, recon_AMC = dist_recon_sharedmap(dshuf, attnWM_nospatial_mean, configs, AttnMazeComp,walkable=walkable)
rcst_corr = recon_accuracy(recon_attnWM, recon_AMC, fms, s_,a_,model, configs,  i_model=15, walkable=walkable,monkey='omega' )
corrs4_shuf.append(rcst_corr.mean(0))
lnm_weights, recon_attnWM, lnm_weights_sp, recon_AMC = dist_recon_sharedmap(mshuf, attnWM_nospatial_mean, configs, AttnMazeComp,walkable=walkable)
rcst_corr = recon_accuracy(recon_attnWM, recon_AMC, fms, s_ ,a_,model, configs,  i_model=15,walkable=walkable, monkey='omega')
corrs4_shuf.append(rcst_corr.mean(0))
corrs4_shuf = np.array(corrs4_shuf)


f = plt.figure(figsize=(6,9))
plt.plot(corrs4[:,0],color=[.1,.4,.7],label='head 1',marker='o',linewidth=10,markersize=25)
plt.plot(corrs4[:,1],color=[.9,.6,.0],label='head 2',marker='o',linewidth=10,markersize=25)
plt.plot(corrs4_shuf[:,0],color=[.1,.4,.7],linestyle='--',marker='o',linewidth=10,markersize=25)
plt.plot(corrs4_shuf[:,1],color=[.9,.6,.0],linestyle='--',marker='o',linewidth=10,markersize=25)
plt.plot(0,corrs4_shuf[0,0],color=[0,0,.0],label='monkey',linestyle='-',linewidth=10)
plt.plot(0,corrs4_shuf[0,0],color=[0,0,.0],label='random',linestyle='--',linewidth=10)
f.axes[0].set_xticks([0,1,2])
f.axes[0].set_xticklabels(['e','d','m'])
f.axes[0].tick_params(axis='x', labelsize=60)
f.axes[0].tick_params(axis='y', labelsize=60)
plt.legend(fontsize=45,loc='center left', bbox_to_anchor=(1.05, 0.5))
plt.show()