# Independent arbitrary-precision Leaver check for scalar m=l, GM=1.
# Input columns n l spin alpha nu_re nu_im matching_omega_im CF_depth
function leaver(nu,x,a,l,depth)
    b=sqrt(1-a*a)
    q=-2x^2/(nu+sqrt(nu^2+8x^2))
    w=sqrt(x^2-q^2)
    u=a^2*q^2
    sq(j)=BigFloat(j^2-l^2)/(4j^2-1)
    diag=l*(l+1)+u*sq(l+1)
    A=diag
    for k in 1:18
        tail=0
        for j=l+36:-2:l+2
            tail=u*u*sq(j)*sq(j-1)/(j*(j+1)+u*(sq(j)+sq(j+1))-A-tail)
        end
        old=A
        A=diag-tail
        A==old && break
    end
    s=2im*(w-a*l/2)/b
    c0=1-2im*w-s
    c1=-4+4im*(w-im*q*(1+b))+2s-2*(w^2+q^2)/q
    c2=3-2im*w-2*(q^2-w^2)/q-s
    c3=2im*(w-im*q)^3/q+2*(w-im*q)^2*b+q^2*a^2+2im*q*a*l-A-1-
       (w-im*q)^2/q+2q*b+s*((w-im*q)^2/q+1)
    c4=(w-im*q)^4/q^2+2im*w*(w-im*q)^2/q-s*(w-im*q)^2/q
    t=complex(BigFloat(-1),BigFloat(0))
    for j=depth:-1:1
        t=(j*(j+c2-3)+c4)/(j*(-2j+c1+2)+c3-(j+1)*(j+c0)*t)
    end
    return c3-c0*t,w
end
function test(line)
    n,l,sp,al,u,v,wref,d=split(line)
    digits=max(90,ceil(Int,-log10(abs(parse(Float64,wref))))+30)
    setprecision(BigFloat,ceil(Int,3.322*digits)) do
        z=complex(parse(BigFloat,u),parse(BigFloat,v))
        a=parse(BigFloat,sp)
        x=parse(BigFloat,al)
        f(nu)=leaver(nu,x,a,parse(Int,l),parse(Int,d))
        prev=z+big"1e-10"
        fprev=f(prev)[1]
        for k=1:12
            fz,w=f(z)
            if abs(fz)<BigFloat(10)^(-digits+14)
                return join((n,l,sp,al,d,wref,Float64(real(w)),Float64(imag(w)),
                             Float64(imag(w)/parse(BigFloat,wref)-1),Float64(abs(fz))),",")
            end
            step=fz*(z-prev)/(fz-fprev)
            prev=z; fprev=fz; z-=step
        end
        error("Leaver convergence failure at $line")
    end
end
println("n,l,spin,alpha,depth,matched_im,leaver_re,leaver_im,relative_difference,residual")
for line in eachline(stdin)
    println(test(line))
    flush(stdout)
end
