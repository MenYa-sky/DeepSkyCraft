from concurrent.futures import CancelledError
from dataclasses import replace
from threading import Event

import numpy as np
import pytest

from deepskycraft import sequence as seq, pipeline as p
from deepskycraft.contracts import CameraPose, CameraPath
from deepskycraft.motion import matched_ticks
from deepskycraft.project_io import ProjectState


def pan(rate, duration, fps):
    def pose(x):
        return CameraPose((x,0.,2.), (x,0.,0.))
    return CameraPath([pose(i*rate/fps) for i in range(round(duration*fps))], fps)


@pytest.mark.parametrize("fps", [12,24,30,60])
def test_join_resamples_only_connected_edges(fps):
    fast, slow = pan(.079,12,fps), pan(.031,14,fps)
    a = matched_ticks(fast, (0.,1.))
    b = matched_ticks(slow, (1.,0.))
    for axis in (a,b):
        assert axis[0] == 0 and axis[-1] == len(axis)-1
        assert np.all(np.diff(axis) > .5)
    np.testing.assert_array_equal(a[:fps*8], np.arange(fps*8))
    np.testing.assert_array_equal(b[4*fps:], np.arange(4*fps,len(b)))
    gap = abs(.079*np.diff(a)[-fps//2] - .031*np.diff(b)[fps//2])
    assert gap < (.079-.031)*.4
    for path in (pan(0.,14,fps),pan(.08,.65,fps)):
        np.testing.assert_array_equal(matched_ticks(path,(1.,1.)),np.arange(path.num_frames))


def test_tone_curve_pins_extremes_and_limits_changes():
    frame = np.tile(np.arange(256,dtype=np.uint8)[None,:,None],(271,1,3))
    for amount in [-90.,0.,90.]:
        new = seq._tone_shift(frame.copy(), amount, .5)
        np.testing.assert_array_equal(new[:,[0,-1]],frame[:,[0,-1]])
        assert np.abs(new.astype(float)-frame).max() <= 12.
        np.testing.assert_array_equal(new[:,:,0],new[:,:,2])
        assert np.all(np.diff(new.astype(float),axis=1)>=0)
    np.testing.assert_array_equal(seq._tone_shift(frame.copy(),4.,0.),frame)


@pytest.mark.parametrize("preview,fps", [(True,24),(False,30)])
def test_automatic_handles_and_correction_are_local(tmp_path,monkeypatch,preview,fps):
    cfg = p.VolumeSceneConfig(tmp_path/"M45.jpg")
    def shot(k,kind):
        camera = p.CameraExportConfig(camera_mode=k,duration_sec=7.,fps=30)
        return seq.Shot(ProjectState(cfg,camera),kind,1.)
    shots = [shot("nebula_canyon","cut"),shot("galaxy_flyby","flow"),shot("starfield_return","match")]
    assert seq.load_cut(seq.save_cut(tmp_path/"test",shots))==shots
    events=[]
    def source(scene,camera,count,edge,light,cancel,flow_edges,joins=(0.,0.)):
        events.append((flow_edges,joins))
        color = 64 if camera.camera_mode=="starfield_return" else 76
        for _ in range(count):
            yield np.full((16,32,3),color,np.uint8)
    monkeypatch.setattr(seq,"_scene_frames",source)
    def render(entries):
        infos=[seq.source_info(s) for s in entries]
        return np.array([im.mean() for im in seq.sequence_frames(
            entries,infos,(32,16),fps,preview=preview,current=(cfg,object()))])
    updated=render(shots)
    assert events==[((False,True),(0.,0.)),((True,True),(0.,1.)),((True,False),(1.,0.))]
    normal=render(shots[:-1]+[replace(shots[-1],transition="flow")])
    assert len(updated)==len(normal)==19*fps
    np.testing.assert_array_equal(updated[:11*fps+1],normal[:11*fps+1])
    np.testing.assert_array_equal(updated[14*fps-1:],normal[14*fps-1:])
    assert np.max(abs(np.diff(updated))) < np.max(abs(np.diff(normal)))
    assert 64 <= updated.min() <= updated.max() <= 76


def test_adjacent_short_overlaps_and_cancel(tmp_path):
    shots = [seq.Shot(tmp_path/'a.mp4',"match",3.)]*4
    counts,overlaps,total = seq.layout(shots,[seq.Timing(12,12,1.)]*4,12)
    assert list(seq._match_windows(shots,counts,overlaps,12))==[(6,12,6),(12,18,6),(18,24,6)]
    assert total==30
    stop=Event()
    frames=(np.zeros((36,48,3),'B') for _ in range(10))
    output=seq._match_levels(frames,(48,36),10,4,stop)
    assert next(output).shape==(36,48,3)
    stop.set()
    with pytest.raises(CancelledError):
        next(output)
