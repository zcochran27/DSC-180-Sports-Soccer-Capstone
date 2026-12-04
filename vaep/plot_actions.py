"""Pitch drawing for the VAEP event review: a pitch and one action (arrow for passes and carries)."""
from __future__ import annotations

from matplotlib.patches import Arc, Circle, Rectangle
import numpy as np


def pitch(ax):
    ax.set_facecolor('#f3f6f1')
    for x,y,w,h in [(0,0,105,68),(0,13.84,16.5,40.32),(88.5,13.84,16.5,40.32),
                    (0,24.84,5.5,18.32),(99.5,24.84,5.5,18.32)]:
        ax.add_patch(Rectangle((x,y),w,h,fill=False,edgecolor='#9aa89b',lw=1))
    ax.plot([52.5,52.5],[0,68],color='#9aa89b',lw=1)
    ax.add_patch(Circle((52.5,34),9.15,fill=False,edgecolor='#9aa89b',lw=1))
    ax.scatter([11,94],[34,34],s=6,color='#9aa89b')
    ax.add_patch(Arc((11,34),18.3,18.3,theta1=-53,theta2=53,color='#9aa89b',lw=1))
    ax.add_patch(Arc((94,34),18.3,18.3,theta1=127,theta2=233,color='#9aa89b',lw=1))
    ax.set(xlim=(-2,107),ylim=(-3,73),aspect='equal')
    ax.set_xticks([]);ax.set_yticks([])
    for s in ax.spines.values():s.set_visible(False)
    ax.annotate('Focal team attacks',xy=(105,71),xytext=(75,71),ha='right',va='center',
                fontsize=8,color='#586759',arrowprops=dict(arrowstyle='->',color='#586759'))


def draw_action(ax,a,focal,highlight=False,label=None):
    if not a.get('action_valid',True):return
    sx,sy,ex,ey=(a[k] for k in ('start_x','start_y','end_x','end_y'))
    if str(a['team_id'])!=str(focal):sx,sy,ex,ey=105-sx,68-sy,105-ex,68-ey
    # Only pass/carry payload endpoints describe observed movement.
    measured=a.get('endpoint_method') in ('provider_pass_endpoint','provider_carry_endpoint')
    color=('#256b58' if a.get('vaep_value',0)>=0 else '#bd4b46') if highlight else '#8e9aa6'
    alpha=1 if highlight else .55
    if measured and np.hypot(ex-sx,ey-sy)>.3:
        ax.annotate('',xy=(ex,ey),xytext=(sx,sy),arrowprops=dict(arrowstyle='-|>',color=color,
                    lw=2.8 if highlight else 1.1,alpha=alpha,linestyle='--' if a['type_name']=='dribble' else '-'))
    ax.scatter([sx],[sy],s=65 if highlight else 20,color=color,alpha=alpha,zorder=5)
    if label:ax.annotate(label,(sx,sy),xytext=(4,5),textcoords='offset points',fontsize=8,color=color)
