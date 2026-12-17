include("mode_grid.jl")
using DelimitedFiles
# All radii in GM. The four participating states have l=m, with n-l=1 or 2.
const GN = 7484169213.942707
const Solar = 1.1219176708765e66
const Mpl = 1.22e28
const Gnodes = 64
const GL = eigen(SymTridiagonal(zeros(Gnodes), [i/sqrt(4i^2-1) for i=1:Gnodes-1]))
const Nodes, Weights = GL.values, 2 .* GL.vectors[1,:].^2

function profile(l,m,c2)
    _,v,ls=angular(l,m,c2)
    y0=ones(Gnodes)/sqrt(4pi)
    for j=1:m
        @. y0 *= -sqrt((2j+1)/(2j))*sqrt(1-Nodes^2)
    end
    out=zeros(Gnodes)
    prev=zeros(Gnodes)
    for j in m:last(ls)
        if iseven(j-first(ls))
            f=v[(j-first(ls))÷2+1]
            @. out+=f*y0
        end
        y0,prev=(Nodes.*y0 .- cosine(j,m).*prev)./cosine(j+1,m),y0
    end
    out
end

struct Bound
    n::Int
    m::Int
    w::ComplexF64
    r::Vector{Float64}
    wave::Vector{ComplexF64}
    theta::Vector{Float64}
    peaks::Int
end

function bound(n,l,nu,alpha,a; pts=2000, terms=3000, depth=30000)
    c,w,q=recurrence(nu,alpha,a,l)
    rp=1+sqrt(1-a*a);rm=2-rp
    sigma=(2rp*w-a*l)/(rp-rm)
    # The continued fraction gives the minimal (decaying at infinity) solution.
    coeff=Vector{ComplexF64}(undef,terms)
    t=1.0+0im
    for j=max(2terms,depth):-1:1
        t=ratio(c,j,t)
        if j<terms
            coeff[j+1]=-t
        end
    end
    coeff[1]=1
    for j=2:terms
        coeff[j]*=coeff[j-1]
    end
    lastterm=something(findlast(b->abs(b)>1e-16,coeff),1)
    rtest=exp10.(range(log10(rp*1.001),log10(500n^2/alpha^2),length=500))
    rho=2alpha^2 .* rtest ./ n
    radialnr=sqrt((2alpha^2/n)^3*factorial(n-l-1)/(2n*factorial(n+l))) .* exp.(-rho./2).*rho.^l
    if n-l==2
        radialnr .*= (2l+2 .-rho)
    end
    tail=something(findlast(x->abs(x)>=1e-50,radialnr),499)
    r=exp10.(range(log10(rp*(1+1e-10)),log10(rtest[min(500,tail+1)]),length=pts))
    z=(r.-rp)./(r.-rm)
    # Horner polynomial with vectorised real and imaginary parts.
    re=zeros(pts);imv=zeros(pts)
    for j in lastterm:-1:1
        br=real(coeff[j]);bi=imag(coeff[j])
        @inbounds @simd for i in eachindex(z)
            re[i]=muladd(re[i],z[i],br)
            imv[i]=muladd(imv[i],z[i],bi)
        end
    end
    R=exp.((-1im*sigma).*log.(z) .+ (nu-1).*log.(r.-rm) .+ q.*r).*complex.(re,imv)
    density=abs2.(R)
    norm=sum(diff(r).*(density[2:end].*r[2:end].^2 .+density[1:end-1].*r[1:end-1].^2))/2
    @assert isfinite(norm) && norm>0
    R./=sqrt(norm)
    cutoff=maximum(density)*1e-10
    peaks=count(i->density[i]>density[i-1] && density[i]>=density[i+1] &&
        density[i]>cutoff,2:length(density)-1)
    Bound(n,l,w,r,R,profile(l,l,a^2*(real(w)^2-alpha^2)),peaks)
end
@inline function interp(y,minx,scale,x)
    u=(x-minx)*scale
    i=clamp(floor(Int,u)+1,1,length(y)-1)
    @inbounds y[i]+(u-(i-1))*(y[i+1]-y[i])
end
function mapbound(b,logr,a,alpha)
    l=b.m
    start=log(b.r[1])
    scale=(length(b.r)-1)/(log(b.r[end])-start)
    R=[interp(b.wave,start,scale,x) for x in logr]
    s2=1-(2l^2+2l-1-2l^2)/((2l-1)*(2l+3))
    r=exp.(logr)
    delta=r.^2 .- 2 .*r .+ a^2
    wt=(real(b.w)/alpha).*((r.^2 .+ a^2).^2 ./delta .- a^2*s2) .- 2a*l/alpha .*r ./delta
    function integrated(v)
        y=abs2.(R).*v
        sum((y[2:end].+y[1:end-1]).*diff(r))/2
    end
    charge=integrated(wt)/integrated(r.^2)
    R,charge
end

function radial_grid(alpha,a,rmax,n;refine=1,eps=1.e-3)
    rp=1+sqrt(1-a*a); rm=2-rp
    h=rp/((.2*(alpha/.03)^2)*21/(n*(2n+1))*refine)
    rmin=rp*(1+eps)
    # Interpolate the inverse of the Kerr tortoise coordinate.
    r=exp.(range(log(rmin),log(rmax),length=100000))
    star=r .+ (2rp/(rp-rm)).*log.((r.-rp)./2) .- (2rm/(rp-rm)).*log.((r.-rm)./2)
    nstep=floor(Int,(star[end]-star[1])/h)+1
    @assert 10<=nstep<=2000000
    rs=Vector{Float64}(undef,nstep)
    j=1
    @inbounds for i=1:nstep
        x=star[end]-(nstep-i)*h
        while j<length(star)-1 && star[j+1]<x
            j+=1
        end
        rs[i]=r[j]+(r[j+1]-r[j])*(x-star[j])/(star[j+1]-star[j])
    end
    rs,h
end

# Horizon-ingoing homogeneous solution and outgoing WKB boundary.
# Use a scale-free Wronskian, so the normalization of both solutions cancels.
function flux(r,h,a,alpha,w,m,l,g0,g2)
    lambda=angular_series(l,m,a^2*(alpha^2-w^2))
    rp=1+sqrt(1-a*a)
    function potential(x)
        delta=x^2-2x+a^2
        d=x^2+a^2
        delta*alpha^2/d+delta*(lambda+a^2*(w^2-alpha^2))/d^2+
          delta*(3x^2-4x+a^2)/d^3-3delta^2*x^2/d^4+
          2a*m*w/d-2a*m*w*delta/d^2-a^2*m^2/d^2
    end
    n=length(r)
    qsq=real(w^2-potential(r[end])); qsq1=real(w^2-potential(r[end-1]))
    (qsq>0 && qsq1>0) || return NaN
    q0=sqrt(qsq); q1=sqrt(qsq1)
    kval=real(sqrt(complex(w^2-alpha^2)))
    delta_h=w-m*a/(2rp)
    theta=2asin((q0+q1)*h/4)
    shot=Vector{ComplexF64}(undef,n)
    shot[1]=sqrt(r[1]^2+a^2)
    shot[2]=exp(-im*delta_h*h)*sqrt(r[2]^2+a^2)
    @inbounds for j=2:n-1
        shot[j+1]=2shot[j]-shot[j-1]+h^2*(potential(r[j])-w^2)*shot[j]
    end
    pivot=n-10
    out=zeros(ComplexF64,12)
    out[1]=1
    out[2]=exp(-im*theta)*sqrt(q0/q1)
    for j=2:11
        out[j+1]=2out[j]-out[j-1]+h^2*(potential(r[n-j+1])-w^2)*out[j]
    end
    for j=1:12
        out[j]/=sqrt(r[n-j+1]^2+a^2)
    end
    @inbounds @simd for j=1:n
        shot[j]/=sqrt(r[j]^2+a^2)
    end
    den=(shot[pivot]*(out[10]-out[12])-out[11]*(shot[pivot+1]-shot[pivot-1]))*
        (r[pivot]^2-2r[pivot]+a^2)/(r[pivot+1]-r[pivot-1])
    I0=0.0+0im
    I2=0.0+0im
    @inbounds for j=1:n
        I0 += shot[j]*g0[j]
        I2 += shot[j]*g2[j]
    end
    abs2((I0+a^2*I2)/den*out[1])*q0/kval
end

function scattering(b1,b2,b3,alpha,a;refine=1,pts=1500,eps=1.e-3,stationary=false,outer=1.)
    mu=alpha/GN
    n=max(b1.n,b2.n,b3.n)
    m=b1.m+b2.m-b3.m
    w=b1.w+b2.w-b3.w
    stationary && (w=complex(real(w)))
    if real(w)<=alpha
        return (0.,real(w)-alpha,NaN)
    end
    kout=sqrt(real(w)^2-alpha^2)
    maxr=outer*max(min(30/kout,5000/alpha^2),5n*(2n+1)/alpha^2)
    loggrid=range(log((1+sqrt(1-a*a))*(1+eps)),log(maxr),length=pts)
    R1,Q1=mapbound(b1,loggrid,a,alpha)
    R2,Q2=b1===b2 ? (R1,Q1) : mapbound(b2,loggrid,a,alpha)
    R3,Q3=mapbound(b3,loggrid,a,alpha)
    charge=Q1*Q2*Q3
    @assert min(Q1,Q2,Q3)>0
    multiplicity=b1===b2 ? 0.5 : 1.0
    source=-multiplicity/(2alpha)^1.5 .* R1 .* R2 .* conj.(R3)
    theta=b1.theta.*b2.theta.*b3.theta.*Weights.*(2pi)
    r,h=radial_grid(alpha,a,maxr,n;refine,eps)
    scale=1/step(loggrid)
    y=[interp(source,first(loggrid),scale,log(u)) for u in r]
    @inbounds for i in eachindex(y)
        y[i]*=(r[min(i+1,end)]-r[max(i-1,1)])/2
    end
    g0=y.*r.^2
    total=0.0
    for l=m:2:(b1.m+b2.m+b3.m)
        ang=profile(l,m,a^2*kout^2)
        A=dot(theta,ang); B=dot(theta,ang.*Nodes.^2)
        total+=flux(r,h,a,alpha,w,m,l,g0.*A,y.*B)
    end
    rate=2alpha*real(sqrt(w^2-alpha^2))*r[end]^2*(mu*Solar/Mpl^2)^2*total/charge
    rate,real(w)-alpha,charge
end
