function T = binatree(X,btt,pw2,brs)
% Binary tree building
%
% X   = coordinates
% btt = binary tree type (VP==0 by default, or KD==1)
% pw2 = tree size (p)
% brs = binary randomization switches 
%       0 = farthest from central point
%       1 = farthest from farther from central point
%       (0 or 1 for each tree level)
%
% T is a structure with fields:
% L = cell array of 2^p VP leaves
% I = leaf index
% P = cell array of the population of each branch (sorted indices)
% B = full binary tree with 2*2^p branches, root in B(2,:);
%     the 2nd column holds the prototype (point closest to the average)
%
% Medians are found by minmedmax_mex (quickselect) if it is compiled for the
% current platform (see build_mex), or by the built-in 'sort' otherwise.
% Equidistant candidates are resolved in favor of the smallest index, so that
% the tree does not depend on rounding errors (same rule in Python).
%
% Copyright J.A.Lee, May 8, 2024.

% size
nbr = size(X,1);
dim = size(X,2);
adv = 1:dim;

% defaults
if nargin<4, brs = 0; end
if nargin<3, pw2 = floor(log2(nbr)); end % one or two per leaf (see below also)
if nargin<2, btt = 0; end % VP by default = 0

% check n
pw2 = min(abs(pw2(1)),floor(log2(nbr))); % one or two per leaf
tp2 = pow2(pw2);

% check binary randomization switches
if length(brs)<pw2+1
    brs = [brs(:);zeros(pw2+1-length(brs),1)];
else
    brs = brs(:);
end
brs = logical(brs);

% compiled quickselect available?
mex = exist('minmedmax_mex','file')==3;

% initialise tree
L = cell(tp2,1); % leaves
P = cell(2*tp2,1); % branch populations
B = zeros(2*tp2,8); % branches
I = zeros(nbr,1); % index of points in leaves (and second half of branches)

% iterative tree construction
Q = cell(2*tp2,2); % queue
Qt = 1; % queue top
Qb = Qt; % queue bottom
Q{Qt,1} = 2; % root in 2nd row of T
Q{Qt,2} = (1:nbr)'; % all points
while Qb<=Qt
    % queue
    cbi = Q{Qb,1}; % current branch index
    v = Q{Qb,2};
    
    % subset
    Xv = X(v,:);
    
    % central point (closest to average)
    cpi = firstmin(sum(bsxfun(@minus, Xv, mean(Xv,1)).^2,2));
    
    if btt==0
        % all dimensions
        sdi = 0;
        sds = adv;
    else
        % dimension with maximum stan.dev.
        [~,sdi] = max(std(Xv,[],1));
        sds = sdi;
    end
    
    % vantage point (farthest from central point)
    [vpi,mxd] = firstmax(sum(bsxfun(@minus, Xv(:,sds), Xv(cpi,sds)).^2,2));
    %[mxd,vpi] = lpsort_mex(-sum(bsxfun(@minus, Xv(:,sds), Xv(cpi,sds)).^2,2)); vpi = vpi(ceil(length(v)/4*rand(1)));

    % vantage point (farthest from farthest, to generate randomness)
    if brs(round(log2(cbi))) % rand(1)>0.5 % 0 
        [vpi,mxd] = firstmax(sum(bsxfun(@minus, Xv(:,sds), Xv(vpi,sds)).^2,2));
    end
    
    % find median of distances to vantage point
    [va0,id0,mi0] = medsplit(sum(bsxfun(@minus, Xv(:,sds), Xv(vpi,sds)).^2,2),mex);
    id1 = sort(id0(    1:mi0)); % sorted => indices remain in ascending order
    id2 = sort(id0(mi0+1:end));
    
    if 2<numel(va0)
        % find quartiles of distances
        [va1,~,mi1] = medsplit(va0(    1:mi0),mex);
        [va2,~,mi2] = medsplit(va0(mi0+1:end),mex);
    else
        va1 = va0(mi0);
        va2 = va0(mi0);
        mi1 = 1;
        mi2 = 1;
    end

    % build tree
    P{cbi,1} = v;
    B(cbi,:) = [numel(va0),v(cpi),v(vpi),va1(mi1),va0(mi0),va2(mi2),mxd(1),sdi];
    % branch population, centroid index, vantage point index, 1st quartile,
    % median, 3rd quartile, max.dist.to centroid, dimension index
    
    % depending on n
    if cbi<=tp2
        % two branches
        
        % left and right branches
        Qt = Qt + 1; Q{Qt,1} = 2*cbi-1; Q{Qt,2} = v(id1);
        Qt = Qt + 1; Q{Qt,1} = 2*cbi  ; Q{Qt,2} = v(id2);
    else
        % single leaf
        
        % population index
        L{cbi-tp2} = v;

        % record leaf indices
        for i = 1:length(v)
            I(v(i)) = cbi-tp2;
        end
    end
    
    % queue
    Q{Qb,2} = []; % free memory
    Qb = Qb + 1;
end

% finalise tree structure
T = struct('L',[],'P',[],'B',B,'X',X,'I',I,'nbr',nbr,'btt',btt,'pw2',pw2,'tp2',tp2);
T.L = L;
T.P = P;

function [y,i,mid] = medsplit(x,mex)
% split a column vector around its median
if mex
    [y,i,mid] = minmedmax_mex(x);
else
    [y,i] = sort(x);
    mid = ceil(numel(x)/2);
end

function i = firstmin(d)
% index of the first minimum, up to rounding errors
i = find(d<=min(d)*(1+1e-9),1);

function [i,m] = firstmax(d)
% index of the first maximum, up to rounding errors
m = max(d);
i = find(d>=m*(1-1e-9),1);
