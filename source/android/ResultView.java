package org.minilab.e2e29;
import android.content.Context;
import android.graphics.*;
import android.widget.TextView;
import android.view.ViewTreeObserver;

// Register before the next traversal. Require the requested text to have been
// drawn by THIS visible view as well as a frame submission callback.
final class ResultView extends TextView {
    private Record.Request pending;
    ResultView(Context context){super(context);}
    void present(Record.Request q,Runnable committed){
        if(!isAttachedToWindow()||!isHardwareAccelerated())throw new IllegalStateException("frame");
        pending=q;
        setText(q.answer);
        ViewTreeObserver tree=getViewTreeObserver();
        tree.registerFrameCommitCallback(()->{
            if(pending!=q)return;
            pending=null;
            if(!q.answer.contentEquals(getText())||!isShown()||!isAttachedToWindow())q.visible=false;
            committed.run();
        });
        invalidate();
        q.stamp(8);
    }
    void clearPending(){pending=null;}
    @Override protected void onDraw(Canvas canvas){
        super.onDraw(canvas);
        Record.Request q=pending;
        if(q==null||q.ns[9]!=0)return;
        Rect r=new Rect();
        q.visible=canvas.isHardwareAccelerated()&&isShown()&&getWindowVisibility()==VISIBLE
           &&getLocalVisibleRect(r)&&r.height()>=getHeight()-1&&r.width()>=getWidth()-1
           &&getHeight()>0&&getWidth()>0&&q.answer.contentEquals(getText());
        q.stamp(9);
    }
}
