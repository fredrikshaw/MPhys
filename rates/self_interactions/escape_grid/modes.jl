# Scalar quasi-bound modes, dimensionless units GM=1. Complex nu tracks the
# radial branch continuously from its hydrogenic principal quantum number.
using LinearAlgebra
const Modes = ((2,1),(3,1),(3,2),(5,4))
const Processes = ((3,3,1),(3,4,1),(4,4,1),(4,4,2))
const Names = ("322_322_211_Inf","322_544_211_Inf","544_544_211_Inf","544_544_311_Inf")

# Derive the angular separation constant by diagonalising L^2 - c^2 cos^2(theta)
# in the fixed-m, fixed-parity spherical basis, using the cosine ladder.
cosine(l,m) = sqrt((l^2-m^2)/(4.0*l^2-1))
function angular(l,m,c2)
    low = m + mod(l-m,2)
    ls=low:2:low+22
    diag=[j*(j+1)-c2*(cosine(j,m)^2+cosine(j+1,m)^2) for j in ls]
    off=[-c2*cosine(j+1,m)*cosine(j+2,m) for j in ls[1:end-1]]
    a=eigen(SymTridiagonal(diag,off))
    j=(l-low)÷2+1
    a.values[j],a.vectors[:,j],ls
end
# Spheroidal separation constant through order c^6, in powers of -c^2.
# The c^4 term uses the products from the two cos^2 ladder couplings.
function angular_series(l,m,u)
    d=l*(l+1.0)
    p=(2d-1-2m^2)/(4d-3)
    q=((l-m-1)*(l-m)*(l+m)*(l+m-1)/((2l-3)*(2l-1)^2) -
        (l+1-m)*(l+2-m)*(l+1+m)*(l+2+m)/((2l+3)^2*(2l+5)))/(2*(2l+1))
    r=4*(4m^2-1)*(d*(121+d*(213+8d*(-37+10d))) -
        2l*(l+1)*(-137+56d*(3+2d))*m^2 + (705+8d*(125+18d))*m^4 -
        15*(1+46m^2))/((2l-5)*(2l-3)*(2l+5)*(2l+7)*(4d-3)^5)
    return d+u*(p+u*(q+u*r))
end

function recurrence(nu,alpha,a,l)
    b=sqrt(1-a*a)
    q=-2alpha^2/(nu+sqrt(nu^2+8alpha^2))
    w=sqrt(alpha^2-q^2)
    L=angular_series(l,l,a^2*q^2)
    shift=2im*(w-a*l/2)/b
    c0=1-2im*w-shift
    c1=-4+4im*(w-im*q*(1+b))+2shift-2*(w^2+q^2)/q
    c2=3-2im*w-2*(q^2-w^2)/q-shift
    c3=2im*(w-im*q)^3/q+2*(w-im*q)^2*b+q^2*a^2+2im*q*a*l-L-1-
       (w-im*q)^2/q+2q*b+shift*((w-im*q)^2/q+1)
    c4=(w-im*q)^4/q^2+2im*w*(w-im*q)^2/q-shift*(w-im*q)^2/q
    return (c0,c1,c2,c3,c4),w,q
end

@inline function ratio(c,j,t)
    c0,c1,c2,c3,c4=c
    return (j*(j+c2-3)+c4)/(j*(-2j+c1+2)+c3-(j+1)*(j+c0)*t)
end

# Invert the continued fraction at the radial overtone rather than at zero,
# so the residual remains well conditioned for the 311 overtone at small alpha.
function residual(nu,alpha,a,n,l,depth)
    c,w,q=recurrence(nu,alpha,a,l)
    t=1.0+0.0im
    # Near synchronisation the inverted 311 equation divides by a small beta_0.
    overtone=(alpha<0.10 && abs(4alpha-a)<0.02) ? 0 : n-l-1
    for j in depth:-1:overtone+1
        t=ratio(c,j,t)
    end
    c0,c1,c2,c3,c4=c
    if overtone==0
        return c3-c0*t
    end
    @assert overtone==1
    return (c1+c3)-2*(1+c0)*t-(c2-2+c4)*c0/c3
end

function root(guess,alpha,a,n,l,depth)
    z=ComplexF64(guess)
    r=residual(z,alpha,a,n,l,depth)
    delta=1e-5+1e-6im
    for j=1:40
        if abs(r)<3e-13
            break
        end
        other=residual(z+delta,alpha,a,n,l,depth)
        step=r*delta/(other-r)
        !isfinite(step) && break
        if abs(step)>0.08
            step *= 0.08/abs(step)
        end
        z-=step
        r=residual(z,alpha,a,n,l,depth)
        delta=abs(step)>2e-9 ? step : 2e-9+0im
        abs(step)<3e-15 && break
    end
    return z,abs(r)
end
function track(a,n,l;depth=30000)
    z=complex(Float64(n),0.)
    dz=0.0+0im
    out=Tuple{ComplexF64,Float64}[]
    for ia=1:120
        alpha=ia/100
        pred = alpha<.07 ? complex(n-6/(2l+1)*alpha^2+2a*alpha^3/((l+.5)*(l+1))) : z+dz
        z1,err=root(pred,alpha,a,n,l,depth)
        if !isfinite(err) || err>2e-8 || abs(z1-z-dz)>0.075
            z1,err=root(z+dz-(6/(2l+1))*1.e-4,alpha,a,n,l,depth)
        end
        if !isfinite(err) || err>2e-8 || abs(z1-z-dz)>0.075
            error("mode continuation failed: $a $n $l $alpha $z $dz $z1 $err")
        end
        dz=z1-z
        z=z1
        push!(out,(z,err))
    end
    return out
end
