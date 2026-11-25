"""Durable legal-RGB frames; H.264 review can be rebuilt even after process death."""
import json
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw


def record_frame(run, episode, step, obs):
    folder=Path(run)/'diagnostic_frames'/f'{episode:03d}';folder.mkdir(parents=True,exist_ok=True)
    images={}
    for name,data in sorted(obs['vision'].items()):
        dest=folder/f'{step:04d}_{name}.jpg';tmp=dest.with_suffix('.tmp')
        Image.fromarray(data['color']).save(tmp,format='JPEG',quality=95)
        tmp.replace(dest);images[name]=str(dest)
    with (folder/'frames.jsonl').open('a') as f:
        f.write(json.dumps(dict(step=step,images=images,state=obs['state']))+'\n')


def encode(rows, output, fps=25):
    cams=['cam_head','cam_left_wrist','cam_right_wrist']
    cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x504',
         '-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-preset','fast','-crf','20',
         '-pix_fmt','yuv420p','-movflags','+faststart',str(output)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        for row in rows:
            canvas=Image.new('RGB',(1920,504));draw=ImageDraw.Draw(canvas)
            for i,c in enumerate(cams):
                if c in row['images']:
                    with Image.open(row['images'][c]) as im:canvas.paste(im.convert('RGB').resize((640,480)),(640*i,24))
                draw.text((i*640+8,5),f'{c} | observed step {row["step"]}',fill='white')
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close();err=proc.stderr.read();code=proc.wait()
        if code:raise RuntimeError(err.decode(errors='replace'))
    finally:
        if proc.poll() is None:proc.kill();proc.wait()
        proc.stderr.close()
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
          '-show_entries','stream=codec_name,pix_fmt,nb_frames','-of','json',str(output)],text=True))['streams'][0]
    if probe['codec_name']!='h264' or probe['pix_fmt']!='yuv420p' or int(probe['nb_frames'])!=len(rows):
        raise RuntimeError('Unexpected diagnostic video encoding/frame count')
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(output),'-f','null','-'],check=True,capture_output=True)
    return dict(path=str(output),**probe)


def render(run):
    run=Path(run);review=run/'review';review.mkdir(exist_ok=True)
    reports=[]
    decisions=[json.loads(l) for l in (run/'decisions.jsonl').read_text().splitlines()] if (run/'decisions.jsonl').exists() else []
    for index in sorted((run/'diagnostic_frames').glob('*/frames.jsonl')):
        rows=[]
        for line in index.read_text().splitlines():
            try:row=json.loads(line)
            except ValueError:break
            if all(Path(p).exists() for p in row['images'].values()):rows.append(row)
        if not rows:continue
        closes=[d['obs_step']-1 for d in decisions if d['episode']==int(index.parent.name)
                and d.get('grasp_diagnostic',{}).get('stage')=='closed']
        start=max(0,min(closes)-20) if closes else rows[0]['step']
        end=min(rows[-1]['step'],(min(closes)+60) if closes else rows[-1]['step'])
        focus=[r for r in rows if start<=r['step']<=end]
        prefix='single_grasp_'+index.parent.name
        reports.append(dict(observed_steps=[rows[0]['step'],rows[-1]['step']],
            note='Actual saved observations only; last executed action may have no observed frame. Not task success.',
            full=encode(rows,review/(prefix+'_three_views_h264.mp4')),
            slow=encode(focus,review/(prefix+'_4x_slow_h264.mp4'),fps=6.25)))
    (review/'single_grasp_video_manifest.json').write_text(json.dumps(reports,indent=2))
    return reports


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args()
    print(json.dumps(render(a.run),indent=2))
