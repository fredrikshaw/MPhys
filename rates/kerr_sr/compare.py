"""Free-field Kerr and previous analytic occupation rates at spin 0.69."""
from pathlib import Path
import argparse,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pack import analytic

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grid",type=Path,default=Path("rates_data/superradiance/kerr/eigenvalues.npz"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--no-tex",action="store_true")
    args=p.parse_args()
    dest=args.output
    dest.mkdir(parents=True,exist_ok=True)
    data=np.load(args.grid)
    x=data["alpha"][1:]
    a=.69
    real=data["GM_omega_real"][1:,69,:]
    im=data["GM_omega_imag"][1:,69,:]
    assert data["spin"][69]==a
    old=np.stack([analytic(int(n),int(l),x,a) for n,l in data["levels"]],axis=1)
    new=2*im/x[:,None]
    with (dest/"levels_spin069.csv").open("w",newline="") as f, (dest/"rate_peaks.csv").open("w",newline="") as g:
        w=csv.writer(f,lineterminator="\n"); z=csv.writer(g,lineterminator="\n")
        w.writerow(["n","l","m","alpha","old_Gamma_over_mu","twice_old","Kerr_Gamma_over_mu","Kerr_over_old","GM_omega_real","GM_omega_imag"])
        z.writerow(["n","l","m","alpha_old","max_old_Gamma_over_mu","alpha_Kerr","max_Kerr_Gamma_over_mu",
                    "ratio_of_peaks","Kerr_over_old_at_Kerr_peak","alpha_at_max_GM_Gamma","max_GM_Gamma","max_at_upper_edge"])
        for j,(n,l) in enumerate(data["levels"]):
            i=old[:,j].argmax(); k=new[:,j].argmax(); q=im[:,j].argmax()
            z.writerow([n,l,l,x[i],old[i,j],x[k],new[k,j],new[k,j]/old[i,j],new[k,j]/old[k,j],x[q],2*im[q,j],k==len(x)-1])
            for t,al in enumerate(x):
                w.writerow([n,l,l,al,old[t,j],2*old[t,j],new[t,j],new[t,j]/old[t,j],real[t,j],im[t,j]])
    colors=["#006d77","#bb3e03","#454f9f","#af3975","#658429","#007cb5","#835c3b"]
    with plt.rc_context({"font.family":"serif","font.serif":["DejaVu Serif" if args.no_tex else "Computer Modern Roman"],
                         "text.usetex":not args.no_tex,"mathtext.fontset":"cm","font.size":12}):
        fig,(ax,bot)=plt.subplots(2,1,figsize=(9.2,7.15),sharex=True,gridspec_kw={"height_ratios":[1.5,1.]})
        fig.subplots_adjust(left=.115,right=.975,top=.938,bottom=.1,hspace=.09)
        for j,(n,l) in enumerate(data["levels"]):
            if n!=l+1 or n>8:continue
            c=colors[l-1]
            def positive(y):return np.where(y>0,y,np.nan)
            ax.plot(x,positive(old[:,j]),color=c,ls="--",lw=1.3)
            ax.plot(x,positive(new[:,j]),color=c,lw=2.)
            pk=new[:,j].argmax()
            ax.text(x[pk]-(.025 if l<6 else .015),new[pk,j]*1.42,r"$%d%d%d$"%(n,l,l),color=c,ha=("center" if l<6 else "right"),va="bottom",fontsize=11)
            ratio=new[:,j]/old[:,j]
            bot.plot(x,np.where(new[:,j]>0,ratio,np.nan),lw=1.95,color=c)
            bot.plot(x,np.where(new[:,j]<0,ratio,np.nan),lw=1.4,ls=":",color=c)
        def style(labels):
            return [Line2D([],[],lw=1.9,ls=s,color="#203141",label=name) for name,s in labels]
        ax.legend(handles=style([("Kerr","-"),("Previous analytic","--")]),loc="upper right",ncol=2,frameon=False)
        bot.legend(handles=style([("Growth","-"),("Absorption",":")]),loc="upper left",frameon=False,ncol=2)
        ax.set(yscale="log",ylim=(1e-27,3e-7),ylabel=r"$\Gamma_N/\mu$  (growth)")
        ax.set_yticks(10.**np.arange(-26,-6,3))
        ax.set_title(r"$\tilde a=0.69$",loc="right",fontsize=13,pad=8)
        bot.set(yscale="log",ylim=(.8,1.2e4),xlabel=r"$\alpha$",ylabel=r"$|\Gamma_{\rm Kerr}/\Gamma_{\rm old}|$")
        bot.set_yticks([1,10,100,1000,10000])
        bot.axhline(2.,color=".43",ls=(0,(5,3)),lw=.9,zorder=0)
        bot.text(.98,.105,r"$2\times$ normalization",ha="right",va="bottom",color=".28",transform=bot.transAxes,fontsize=10,bbox=dict(fc="white",ec="none",pad=.6))
        for pane in (ax,bot):
            pane.set_xlim(.0,1.22);pane.set_xticks(np.arange(0,1.21,.1));pane.grid(color=".88",ls="--",lw=.65);pane.set_axisbelow(True)
        for ext in ["png","pdf"]:
            fig.savefig(dest/("sr_rates."+ext),dpi=230)
        plt.close(fig)

if __name__=="__main__": main()
