START=(-2,4,0,2)
MAX_STEPS=30
ACTION_NAMES=('关推进器','向上推','向左上推','向右上推')
ACCELERATION=((0,1),(0,-1),(-1,0),(1,0))
def step(state,action):
    x,h,vx,vy=state
    dx,dy=ACCELERATION[action]
    vx+=dx; vy+=dy
    return x+vx,max(0,h-vy),vx,vy
def landing_result(state):
    x,h,vx,vy=state
    if h>0:return '飞行中'
    if abs(x)>1:return '落在平台外'
    if abs(vx)>1 or vy>1:return '触地过快'
    return '软着陆'
