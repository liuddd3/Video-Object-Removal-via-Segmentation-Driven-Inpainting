import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import cv2
import numpy as np
import torch
import torchvision

IMAGE_EXTENSIONS={'.png','.jpg','.jpeg','.bmp','.tif','.tiff','.webp'}

COCO_CLASS_NAMES={
    1:'person',2:'bicycle',3:'car',4:'motorcycle',5:'airplane',6:'bus',
    7:'train',8:'truck',9:'boat',10:'traffic light',11:'fire hydrant',
    12:'stop sign',13:'parking meter',14:'bench',15:'bird',16:'cat',
    17:'dog',18:'horse',19:'sheep',20:'cow',21:'elephant',22:'bear',
    23:'zebra',24:'giraffe',25:'backpack',26:'umbrella',27:'handbag',
    28:'tie',29:'suitcase',30:'frisbee',31:'skis',32:'snowboard',
    33:'sports ball',34:'kite',35:'baseball bat',36:'baseball glove',
    37:'skateboard',38:'surfboard',39:'tennis racket',40:'bottle',
    41:'wine glass',42:'cup',43:'fork',44:'knife',45:'spoon',46:'bowl',
    47:'banana',48:'apple',49:'sandwich',50:'orange',51:'broccoli',
    52:'carrot',53:'hot dog',54:'pizza',55:'donut',56:'cake',
    57:'chair',58:'couch',59:'potted plant',60:'bed',61:'dining table',
    62:'toilet',63:'tv',64:'laptop',65:'mouse',66:'remote',67:'keyboard',
    68:'cell phone',69:'microwave',70:'oven',71:'toaster',72:'sink',
    73:'refrigerator',74:'book',75:'clock',76:'vase',77:'scissors',
    78:'teddy bear',79:'hair drier',80:'toothbrush',
}

def parse_args()->argparse.Namespace:
    p=argparse.ArgumentParser(description='Part 1 baseline: segmentation + optical-flow dynamic filtering + temporal inpainting')
    p.add_argument('--input',type=str,required=True,help='Input video path or image-sequence directory')
    p.add_argument('--output',type=str,required=True,help='Output video path')
    p.add_argument('--fps',type=float,default=30.0,help='FPS used when input is an image-sequence directory')
    p.add_argument('--model',type=str,default='yolov8n-seg.pt',help='Ultralytics segmentation model path/name')
    p.add_argument('--classes',type=str,default='person,bicycle,car,motorcycle,bus,truck,bird,cat,dog,horse,sheep,cow',help='Dynamic class names (comma-separated)')
    p.add_argument('--motion-thresh',type=float,default=1.5,help='Median optical-flow threshold')
    p.add_argument('--min-points',type=int,default=8,help='Minimum tracked points')
    p.add_argument('--dilate-kernel',type=int,default=9,help='Mask dilation kernel size')
    p.add_argument('--dilate-iter',type=int,default=1,help='Mask dilation iterations')
    p.add_argument('--search-radius',type=int,default=15,help='Temporal search radius')
    p.add_argument('--inpaint-radius',type=float,default=3.0,help='cv2.inpaint radius')
    p.add_argument('--inpaint-method',type=str,default='telea',choices=['telea','ns'],help='Inpaint method')
    p.add_argument('--device',type=str,default=None,help='Device for model inference (cuda/cpu)')
    p.add_argument('--model-type',type=str,default='yolo',choices=['yolo','maskrcnn'],help='Segmentation model type')
    p.add_argument('--save-masks-dir',type=str,default=None,help='Optional directory to save predicted masks')
    p.add_argument('--temporal-gap-fill',action='store_true',help='Fill 1-frame mask gaps using adjacent frames')
    p.add_argument('--skip-motion-filter',action='store_true',help='Treat selected classes as dynamic without optical-flow filtering')
    p.add_argument('--no-temporal',action='store_true',help='Disable temporal background propagation (pure cv2.inpaint)')
    p.add_argument('--eval-mask-dir',type=str,default=None,help='Optional directory containing GT masks')
    p.add_argument('--eval-original-frames',type=str,default=None,help='Directory of original frames for PSNR/SSIM evaluation')
    p.add_argument('--eval-part-name',type=str,default='Part 1',help='Printed label for evaluation summary')
    p.add_argument('--jr-threshold',type=float,default=0.5,help='IoU threshold for JR')
    return p.parse_args()

def read_video(path:str)->Tuple[List[np.ndarray],float]:
    cap=cv2.VideoCapture(path)
    if not cap.isOpened(): raise FileNotFoundError(f'Cannot open video: {path}')
    fps=cap.get(cv2.CAP_PROP_FPS)
    if fps<=0: fps=25.0
    frames=[]
    while True:
        ok,frame=cap.read()
        if not ok: break
        frames.append(frame)
    cap.release()
    if not frames: raise ValueError(f'No frames found in video: {path}')
    return frames,fps

def read_image_sequence(directory:str,fps:float)->Tuple[List[np.ndarray],float]:
    seq_dir=Path(directory)
    if not seq_dir.is_dir(): raise FileNotFoundError(f'Input image directory not found: {directory}')
    image_paths=sorted(p for p in seq_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not image_paths: raise ValueError(f'No image files found in directory: {directory}')
    frames=[]; first_shape=None
    for path in image_paths:
        frame=cv2.imread(str(path),cv2.IMREAD_COLOR)
        if frame is None: raise ValueError(f'Failed to read image: {path}')
        if first_shape is None: first_shape=frame.shape[:2]
        elif frame.shape[:2]!=first_shape: raise ValueError(f'Image size mismatch in sequence: {path}')
        frames.append(frame)
    return frames,fps

def read_input_frames(path:str,fps_for_images:float)->Tuple[List[np.ndarray],float]:
    p=Path(path)
    if p.is_dir(): return read_image_sequence(path,fps_for_images)
    if p.is_file(): return read_video(path)
    raise FileNotFoundError(f'Input path not found: {path}')

def build_class_id_set(model_names:dict,class_names:Sequence[str])->Set[int]:
    normalized={x.strip().lower() for x in class_names if x.strip()}; id_set:set[int]=set()
    for cid,cname in model_names.items():
        if str(cname).lower() in normalized: id_set.add(int(cid))
    return id_set

def is_mask_dynamic(prev_gray:np.ndarray,curr_gray:np.ndarray,mask_u8:np.ndarray,motion_thresh:float,min_points:int)->bool:
    points=cv2.goodFeaturesToTrack(prev_gray,maxCorners=200,qualityLevel=0.01,minDistance=4,mask=mask_u8)
    if points is None or len(points)<min_points: return False
    next_points,status,_=cv2.calcOpticalFlowPyrLK(prev_gray,curr_gray,points,None,winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,0.01))
    if next_points is None or status is None: return False
    status=status.reshape(-1).astype(bool)
    if status.sum()<min_points: return False
    valid_prev=points.reshape(-1,2)[status]; valid_curr=next_points.reshape(-1,2)[status]
    return float(np.median(np.linalg.norm(valid_curr-valid_prev,axis=1)))>=motion_thresh

def temporal_gap_fill_masks(masks:Sequence[np.ndarray])->List[np.ndarray]:
    if len(masks)<3: return [m.copy() for m in masks]
    smoothed=[m.copy() for m in masks]
    for i in range(1,len(masks)-1):
        if (not np.any(masks[i]>0)) and np.any(masks[i-1]>0) and np.any(masks[i+1]>0):
            smoothed[i]=cv2.bitwise_or(masks[i-1],masks[i+1])
    if not np.any(smoothed[0]>0) and np.any(smoothed[1]>0): smoothed[0]=smoothed[1].copy()
    if not np.any(smoothed[-1]>0) and np.any(smoothed[-2]>0): smoothed[-1]=smoothed[-2].copy()
    return smoothed

def extract_dynamic_masks_maskrcnn(frames,model,device,keep_class_ids,motion_thresh,min_points,dilate_kernel,dilate_iter,temporal_gap_fill,skip_motion_filter):
    gray_frames=[cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in frames]
    h,w=gray_frames[0].shape
    kernel_size=max(1,dilate_kernel)
    if kernel_size%2==0: kernel_size+=1
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(kernel_size,kernel_size))
    dev=torch.device(device) if device else (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    model.to(dev); model.eval()
    masks_out=[]
    for i,frame in enumerate(frames):
        frame_rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        img_tensor=torch.from_numpy(frame_rgb).permute(2,0,1).float()/255.0
        img_tensor=img_tensor.unsqueeze(0).to(dev)
        with torch.no_grad():
            predictions=model(img_tensor)[0]
        frame_mask=np.zeros((h,w),dtype=np.uint8)
        for box,label,score,mask_data in zip(
            predictions['boxes'],predictions['labels'],predictions['scores'],predictions['masks']):
            if int(label.item()) not in keep_class_ids: continue
            if float(score.item())<0.5: continue
            m=(mask_data[0].cpu().numpy()>0.5).astype(np.uint8)*255
            if m.shape!=(h,w): m=cv2.resize(m,(w,h),interpolation=cv2.INTER_NEAREST)
            dynamic=skip_motion_filter or i==0 or is_mask_dynamic(gray_frames[i-1],gray_frames[i],m,motion_thresh,min_points)
            if dynamic: frame_mask=cv2.bitwise_or(frame_mask,m)
        if dilate_iter>0:
            frame_mask=cv2.dilate(frame_mask,kernel,iterations=dilate_iter)
        masks_out.append(frame_mask)
        if (i+1)%10==0 or i==len(frames)-1: print(f'[Mask-RCNN] processed {i+1}/{len(frames)} frames')
    if temporal_gap_fill:
        masks_out=temporal_gap_fill_masks(masks_out)
        print('[Mask-RCNN] temporal gap fill applied')
    return masks_out

def extract_dynamic_masks(frames:Sequence[np.ndarray],yolo_model,device:Optional[str],keep_class_ids:Set[int],motion_thresh:float,min_points:int,dilate_kernel:int,dilate_iter:int,temporal_gap_fill:bool,skip_motion_filter:bool)->List[np.ndarray]:
    gray_frames=[cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in frames]
    h,w=gray_frames[0].shape
    kernel_size=max(1,dilate_kernel)
    if kernel_size%2==0: kernel_size+=1
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(kernel_size,kernel_size))
    masks_out=[]
    for i,frame in enumerate(frames):
        results=yolo_model.predict(source=frame,verbose=False,device=device,conf=0.25,iou=0.7)
        result=results[0]; frame_mask=np.zeros((h,w),dtype=np.uint8)
        if result.masks is not None and result.boxes is not None:
            classes=result.boxes.cls.detach().cpu().numpy().astype(int)
            inst_masks=result.masks.data.detach().cpu().numpy()
            for cls_id,m in zip(classes,inst_masks):
                if cls_id not in keep_class_ids: continue
                m_bin=(m>0.5).astype(np.uint8)*255
                if m_bin.shape!=(h,w): m_bin=cv2.resize(m_bin,(w,h),interpolation=cv2.INTER_NEAREST)
                dynamic=skip_motion_filter or i==0 or is_mask_dynamic(gray_frames[i-1],gray_frames[i],m_bin,motion_thresh,min_points)
                if dynamic: frame_mask=cv2.bitwise_or(frame_mask,m_bin)
        if dilate_iter>0:
            frame_mask=cv2.dilate(frame_mask,kernel,iterations=dilate_iter)
        masks_out.append(frame_mask)
        if (i+1)%10==0 or i==len(frames)-1: print(f'[Mask] processed {i+1}/{len(frames)} frames')
    if temporal_gap_fill:
        masks_out=temporal_gap_fill_masks(masks_out)
        print('[Mask] temporal gap fill applied')
    return masks_out

def temporal_background_fill(frames:Sequence[np.ndarray],masks:Sequence[np.ndarray],search_radius:int,inpaint_radius:float,inpaint_method:str,no_temporal:bool=False)->List[np.ndarray]:
    num=len(frames); repaired=[]; method=cv2.INPAINT_TELEA if inpaint_method=='telea' else cv2.INPAINT_NS
    for i in range(num):
        frame=frames[i].copy(); mask=masks[i]>0
        if not np.any(mask): repaired.append(frame); continue
        if not no_temporal:
            filled=np.zeros(mask.shape,dtype=bool)
            for r in range(1,max(1,search_radius)+1):
                for j in (i-r,i+r):
                    if j<0 or j>=num: continue
                    donor_mask=masks[j]>0; valid=mask & (~filled) & (~donor_mask)
                    if np.any(valid): frame[valid]=frames[j][valid]; filled[valid]=True
                if np.all(filled[mask]): break
            remaining=mask & (~filled)
        else:
            remaining=mask
        if np.any(remaining): frame=cv2.inpaint(frame,remaining.astype(np.uint8)*255,inpaint_radius,method)
        repaired.append(frame)
        if (i+1)%10==0 or i==num-1: print(f'[Inpaint] processed {i+1}/{num} frames')
    return repaired

def write_video(path:str,frames:Sequence[np.ndarray],fps:float)->None:
    h,w=frames[0].shape[:2]
    writer=cv2.VideoWriter(path,cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    if not writer.isOpened(): raise RuntimeError(f'Cannot open VideoWriter for: {path}')
    for f in frames: writer.write(f)
    writer.release()

def save_masks(mask_dir:str,masks:Sequence[np.ndarray])->None:
    out_dir=Path(mask_dir); out_dir.mkdir(parents=True,exist_ok=True)
    for idx,mask in enumerate(masks):
        out_path=out_dir/f'{idx:05d}.png'
        if not cv2.imwrite(str(out_path),mask): raise RuntimeError(f'Failed to save mask: {out_path}')
    print(f'Saved {len(masks)} masks to: {out_dir}')

def load_mask_sequence(mask_dir:str,expected_shape:Tuple[int,int])->List[np.ndarray]:
    mask_path=Path(mask_dir)
    if not mask_path.is_dir(): raise FileNotFoundError(f'Ground-truth mask directory not found: {mask_dir}')
    files=sorted(p for p in mask_path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not files: raise ValueError(f'No mask image files found in: {mask_dir}')
    h,w=expected_shape; gt_masks=[]
    for path in files:
        mask=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        if mask is None: raise ValueError(f'Failed to read mask image: {path}')
        if mask.shape!=expected_shape: mask=cv2.resize(mask,(w,h),interpolation=cv2.INTER_NEAREST)
        gt_masks.append((mask>0).astype(np.uint8))
    return gt_masks

def mask_iou(pred_mask:np.ndarray,gt_mask:np.ndarray)->float:
    pred_bool=pred_mask>0; gt_bool=gt_mask>0; union=np.logical_or(pred_bool,gt_bool).sum()
    if union==0: return 1.0
    return float(np.logical_and(pred_bool,gt_bool).sum()/union)

def compute_psnr(original:np.ndarray,restored:np.ndarray)->float:
    mse=np.mean((original.astype(np.float64)-restored.astype(np.float64))**2)
    if mse==0: return float('inf')
    return float(20*np.log10(255.0/np.sqrt(mse)))

def compute_ssim(original:np.ndarray,restored:np.ndarray)->float:
    C1=(0.01*255)**2; C2=(0.03*255)**2
    orig=original.astype(np.float64); rest=restored.astype(np.float64)
    mu_x=cv2.GaussianBlur(orig,(11,11),1.5); mu_y=cv2.GaussianBlur(rest,(11,11),1.5)
    sigma_x2=cv2.GaussianBlur(orig**2,(11,11),1.5)-mu_x**2
    sigma_y2=cv2.GaussianBlur(rest**2,(11,11),1.5)-mu_y**2
    sigma_xy=cv2.GaussianBlur(orig*rest,(11,11),1.5)-mu_x*mu_y
    num=(2*mu_x*mu_y+C1)*(2*sigma_xy+C2)
    den=(mu_x**2+mu_y**2+C1)*(sigma_x2+sigma_y2+C2)
    return float(np.mean(num/(den+1e-10)))

def compute_lpips(original:np.ndarray,restored:np.ndarray)->float:
    """Learned Perceptual Image Patch Similarity (lower is better, 0=identical)."""
    import lpips
    import torch
    if not hasattr(compute_lpips,'_model'):
        compute_lpips._model=lpips.LPIPS(net='alex',verbose=False)
    orig_tensor=torch.from_numpy(original).permute(2,0,1).float()/127.5-1.0
    rest_tensor=torch.from_numpy(restored).permute(2,0,1).float()/127.5-1.0
    with torch.no_grad():
        d=compute_lpips._model(orig_tensor.unsqueeze(0),rest_tensor.unsqueeze(0))
    return float(d.item())

def boundary_f1(pred_mask:np.ndarray,gt_mask:np.ndarray,dilate_radius:int=3)->float:
    pred_bool=pred_mask>0; gt_bool=gt_mask>0
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*dilate_radius+1,2*dilate_radius+1))
    pred_boundary=cv2.dilate(pred_bool.astype(np.uint8),kernel)-cv2.erode(pred_bool.astype(np.uint8),kernel)
    gt_boundary=cv2.dilate(gt_bool.astype(np.uint8),kernel)-cv2.erode(gt_bool.astype(np.uint8),kernel)
    pred_boundary_bool=pred_boundary>0; gt_boundary_bool=gt_boundary>0
    tp=int((pred_boundary_bool & gt_boundary_bool).sum())
    fp=int(pred_boundary_bool.sum())-tp; fn=int(gt_boundary_bool.sum())-tp
    precision=tp/(tp+fp) if (tp+fp)>0 else 0.0
    recall=tp/(tp+fn) if (tp+fn)>0 else 0.0
    return 2*precision*recall/(precision+recall) if (precision+recall)>0 else 0.0

def evaluate_mask_quality(pred_masks:Sequence[np.ndarray],gt_masks:Sequence[np.ndarray],jr_threshold:float)->Tuple[float,float,List[float]]:
    if len(pred_masks)!=len(gt_masks): raise ValueError(f'Prediction / GT frame count mismatch: {len(pred_masks)} vs {len(gt_masks)}')
    ious=[mask_iou(pred,gt) for pred,gt in zip(pred_masks,gt_masks)]
    jm=float(np.mean(ious)) if ious else 0.0; jr=float(np.mean(np.array(ious)>=jr_threshold)) if ious else 0.0
    return jm,jr,ious

def main()->None:
    args=parse_args(); class_names=[x.strip() for x in args.classes.split(',') if x.strip()]
    if not class_names: raise ValueError('--classes cannot be empty')
    print('[1/6] Loading input frames...')
    frames,fps=read_input_frames(args.input,args.fps)
    print(f'Input loaded: {len(frames)} frames @ {fps:.2f} FPS')
    print('[2/6] Loading segmentation model...')
    if args.model_type=='yolo':
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError("Missing dependency 'ultralytics'. Install with: pip install ultralytics") from exc
        model=YOLO(args.model)
        keep_ids=build_class_id_set(model.names,class_names)
        if not keep_ids:
            available=', '.join(str(v) for _,v in model.names.items())
            raise ValueError(f'None of classes {class_names} found in model labels. Available labels: {available}')
    else:
        model=torchvision.models.detection.maskrcnn_resnet50_fpn(pretrained=True)
        name_to_id={v:k for k,v in COCO_CLASS_NAMES.items()}
        keep_ids=set()
        for name in class_names:
            if name in name_to_id: keep_ids.add(name_to_id[name])
        if not keep_ids:
            available=', '.join(sorted(COCO_CLASS_NAMES.values()))
            raise ValueError(f'None of classes {class_names} found in COCO labels. Available labels: {available}')
    print(f'Target class ids: {sorted(keep_ids)}')
    print('[3/6] Extracting dynamic masks...')
    if args.model_type=='yolo':
        masks=extract_dynamic_masks(frames,model,args.device,keep_ids,args.motion_thresh,args.min_points,args.dilate_kernel,args.dilate_iter,args.temporal_gap_fill,args.skip_motion_filter)
    else:
        masks=extract_dynamic_masks_maskrcnn(frames,model,args.device,keep_ids,args.motion_thresh,args.min_points,args.dilate_kernel,args.dilate_iter,args.temporal_gap_fill,args.skip_motion_filter)
    if args.save_masks_dir:
        print('[4/6] Saving predicted masks...'); save_masks(args.save_masks_dir,masks)
    else:
        print('[4/6] Skipping mask export...')
    print('[5/6] Restoring background...')
    restored=temporal_background_fill(frames,masks,args.search_radius,args.inpaint_radius,args.inpaint_method,args.no_temporal)
    print('[6/6] Writing output...')
    write_video(args.output,restored,fps); print(f'Done. Saved to: {args.output}')
    if args.eval_mask_dir:
        print('[Eval] Loading ground-truth masks...')
        h,w=frames[0].shape[:2]
        gt_masks=load_mask_sequence(args.eval_mask_dir,(h,w))
        jm,jr,ious=evaluate_mask_quality(masks,gt_masks,args.jr_threshold)
        bf1s=[boundary_f1(pred,gt) for pred,gt in zip(masks,gt_masks)]
        mean_bf1=float(np.mean(bf1s)) if bf1s else 0.0
        print(f'\n=== Mask Quality ({args.eval_part_name}) ===')
        print(f'IoU mean (JM):   {jm:.4f}')
        print(f'IoU recall (JR): {jr:.4f}  (threshold={args.jr_threshold:.2f})')
        print(f'Boundary F1:      {mean_bf1:.4f}')
        print(f'Frames:           {len(ious)}')
    if args.eval_original_frames:
        print('[Eval] Loading original frames for PSNR/SSIM...')
        orig_frames,_=read_input_frames(args.eval_original_frames,args.fps)
        if len(orig_frames)!=len(restored):
            print(f'Warning: original frame count {len(orig_frames)} != restored {len(restored)}, using min')
        n=min(len(orig_frames),len(restored))
        psnrs=[compute_psnr(orig_frames[i],restored[i]) for i in range(n)]
        ssims=[compute_ssim(orig_frames[i],restored[i]) for i in range(n)]
        mean_psnr=float(np.mean(psnrs)); mean_ssim=float(np.mean(ssims))
        print(f'\n=== Video Quality ({args.eval_part_name}) ===')
        print(f'PSNR mean:  {mean_psnr:.4f} dB')
        print(f'SSIM mean:  {mean_ssim:.4f}')
        print(f'Frames:     {n}')

if __name__=='__main__':
    main()
