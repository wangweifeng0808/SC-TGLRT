function [scores,rho,info] = SC_TGLRT(cube,s,t,workers)
%SC_TGLRT Detect multipixel anomalies in a rows-by-columns-by-bands cube.
%   [scores,rho,info] = SC_TGLRT(cube,s,t) runs serially. Optional workers
%   limits parallel execution. Larger scores indicate stronger anomalies.
if nargin < 4, workers = 1; end
validateattributes(cube,{'numeric'},{'nonempty','real','finite'});
assert(ndims(cube)<=3,'Expected a 2-D image or 3-D spectral cube.');
validateattributes(workers,{'numeric'},{'scalar','integer','positive','finite'});
validateattributes(s,{'numeric'},{'scalar','integer','positive','finite'});
validateattributes(t,{'numeric'},{'scalar','integer','positive','finite'});
[h,w,d] = size(cube);
p = (t-1)/2;
assert(p<=min(h,w),'Outer window is too large for symmetric padding.');
geom = window_geometry(s,t);
opts = struct('max_iter',10,'tolerance',1e-3,'search_tolerance',1e-3, ...
              'delta',1e-5,'rho_max',0.95);
% Scale each band independently. Constant bands contribute zero variance.
X = reshape(double(cube),h*w,d);
X = X-min(X);
scale = max(X);
assert(any(scale>0),'At least one band must have nonzero variance.');
scale(scale==0) = 1;
X = X./scale;
% Match the paper implementation: learn directions from the covariance,
% then project the normalized spectra without subtracting the sample mean.
[U,v] = eig(cov(X),'vector');
[v,order] = sort(max(v,0),'descend');
retained = cumsum(v)/sum(v);
K = find(retained>=0.9999,1);
Y = reshape(X*U(:,order(1:K)),h,w,K);
Y = Y([p:-1:1 1:h h:-1:h-p+1],[p:-1:1 1:w w:-1:w-p+1],:);
[scores,rho] = score_map(Y,h,w,geom,opts,workers);
info = struct('K',K,'retained',retained(K),'s',s,'t',t,'options',opts);
end

function [scores, rhoMap] = score_map(padded, h, w, geometry, options, workers)
% Score the original inner window using the fit to the actual outer samples.
d = size(padded,3);
scores = zeros(h,w);
rhoMap = zeros(h,w);
if workers > 1
    parfor (row = 1:h, workers)
        [values,correlations] = score_row(padded,row,w,d,geometry,options);
        scores(row,:) = values;
        rhoMap(row,:) = correlations;
    end
else
    for row = 1:h
        [scores(row,:),rhoMap(row,:)] = score_row(padded,row,w,d,geometry,options);
    end
end
end

function [scores, rhoMap] = score_row(image,row,w,d,geometry,options)
scores = zeros(1,w);
rhoMap = zeros(1,w);
t = geometry.t;
for col = 1:w
    Y = reshape(image(row:row+t-1,col:col+t-1,:),t^2,d).';
    state = fit_gem(Y(:,geometry.observed),geometry,options);
    H = spectral_gram(Y(:,geometry.test),state);
    scores(col) = detection_score(H,geometry.s,state.rho);
    rhoMap(col) = state.rho;
end
end

function geom = window_geometry(s, t)
%WINDOW_GEOMETRY Keep the detection window and the unobserved background distinct.
if any(mod([s,t],2) ~= 1) || s < 1 || s >= t
    error('sctglrt:Window','Require odd s,t and s < t.');
end
geom.s = s;
geom.t = t;
geom.area = t^2;
mid = (t+1)/2;
[row,col] = ndgrid(1:t,1:t);
radius = max(abs(row-mid),abs(col-mid));
geom.test = find(radius <= (s-1)/2);
geom.missing = find(radius <= (s-1)/2);
geom.observed = find(radius > (s-1)/2);
off = spdiags(ones(t,1),1,t,t);
A0 = speye(t);
A1 = -(off+off');
A2 = spdiags([0;ones(t-2,1);0],0,t,t);
geom.basis = {kron(A0,A0),kron(A0,A1)+kron(A1,A0), ...
    kron(A0,A2)+kron(A1,A1)+kron(A2,A0), ...
    kron(A1,A2)+kron(A2,A1),kron(A2,A2)};
geom.missing_basis = cellfun(@(G) G(geom.missing,geom.missing), ...
    geom.basis,'UniformOutput',false);
end

function [state,iter] = fit_gem(Yo,geom,opts)
%FIT_GEM Shared-AR(1) GEM with the original additive loading convention.
% The current implementation profiles T+delta*I and updates Sigma=T/t^2+delta*I.
[state.Q,R] = qr(Yo,0);
state.rho = 0;
state.d = size(Yo,1);
state.alpha = opts.delta;
state.K = (R*R')/size(Yo,2);
r = size(R,1);
Id = eye(r);
m = numel(geom.missing);
missing_id = eye(m);
D = zeros(r,geom.area);
D(:,geom.observed) = R;

search = optimset('Display','off','TolX',opts.search_tolerance, ...
        'MaxFunEvals',500,'MaxIter',500);

for iter = 1:opts.max_iter
    rho = state.rho;
    [D,W] = conditional_completion(D,R,geom,rho,missing_id);
    B = cellfun(@(G) D*G*D',geom.basis,'UniformOutput',false);
    gamma = cellfun(@(G) full(sum(sum(W.*G))),geom.missing_basis);
    objective = @(trial) profile(trial,B,gamma,state,geom,opts.delta,Id);
    [candidate,J] = fminbnd(objective,0,opts.rho_max,search);
    if J <= objective(rho)
        rho = candidate;
    end
    [c,scatter] = combine(rho,B,gamma);
    next_alpha = c*state.alpha/geom.area + opts.delta;
    next_K = (c*state.K + scatter)/geom.area;
    next_K = (next_K+next_K')/2;
    old_sub = state.K+state.alpha*Id;
    change_alpha = next_alpha-state.alpha;
    delta_sub = (next_K-state.K)+change_alpha*Id;
    untouched = state.d-r;
    covariance_change = sqrt((sum(delta_sub(:).^2)+untouched*change_alpha^2) / ...
        (sum(old_sub(:).^2)+untouched*state.alpha^2));
    done = abs(rho-state.rho) < opts.tolerance && covariance_change < opts.tolerance;
    state.alpha = next_alpha;
    state.K = next_K;
    state.rho = rho;
    if done
        break;
    end
end
end

function [D,W,G] = conditional_completion(D,R,geom,rho,missing_id)
P = ar_precision(geom.t,rho);
G = kron(P,P);
L = chol(G(geom.missing,geom.missing),'lower');
W = L'\(L\missing_id);
D(:,geom.missing) = -(L'\(L\(G(geom.missing,geom.observed)*R'))).';
end

function J = profile(rho,B,gamma,state,geom,delta,Id)
[c,T] = combine(rho,B,gamma);
alpha = c*state.alpha+delta;
block = c*state.K + T;
[L,flag] = chol((block+block')/2+alpha*Id,'lower');
if flag ~= 0 || alpha <= 0
    J = Inf;
    return;
end
logdet = 2*sum(log(diag(L))) + (state.d-size(Id,1))*log(alpha);
J = geom.area*logdet + 2*state.d*geom.t*(geom.t-1)*log1p(-rho^2);
end

function [c,T] = combine(rho,B,gamma)
weights = rho.^(0:4);
denom = (1-rho^2)^2;
T = (B{1}+weights(2)*B{2}+weights(3)*B{3}+weights(4)*B{4}+weights(5)*B{5})/denom;
c = sum(weights.*gamma)/denom;
end

function P = ar_precision(n, rho)
%PRECISION Exact AR(1) inverse, including the one-pixel case.
if n == 1
    P = sparse(1);
    return;
end
e = ones(n, 1);
P = spdiags([-rho*e, (1+rho^2)*e, -rho*e], -1:1, n, n);
P(1, 1) = 1;
P(n, n) = 1;
P = P / (1-rho^2);
end

function H = spectral_gram(X,state)
%GRAM Spectral whitening, before applying any spatial precision.
r = size(state.K,1);
L = chol(state.K+state.alpha*eye(r),'lower');
Z = state.Q'*X;
Y = L\Z;
H = Y'*Y;
if r < state.d
    E = X-state.Q*Z;
    H = H + E'*E/state.alpha;
end
end

function value = detection_score(H,s,rho)
%SCORE Largest eigenvalue with the specified spatial precision.
if rho ~= 0
    P = ar_precision(s,rho);
    L = chol(full(kron(P,P)),'lower');
    H = L'*H*L;
end
value = max(eig((H+H')/2));
end
