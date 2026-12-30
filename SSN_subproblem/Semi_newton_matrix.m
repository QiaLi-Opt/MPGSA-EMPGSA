function [Z,j,Lam,r_l,stop_flag,info] = Semi_newton_matrix(n,r,X,t, B,mut,inner_tol,prox_fun,inner_max_iter,Lam0,Dn,pDn)
%find the zero of X'*Z(Lam)+ Z(Lam)'*X=2*I, where z(Lam) is the proximal
%point of B+2*t*X*Lam      %prox_number=0;
% Existing five outputs are unchanged; INFO records the internal solve path.
validateattributes(t,{'numeric'},{'scalar','real','finite','positive'});
validateattributes(mut,{'numeric'},{'scalar','real','finite','nonnegative'});
validateattributes(inner_tol,{'numeric'},{'scalar','real','finite','positive'});
validateattributes(inner_max_iter,{'numeric'},{'scalar','integer','nonnegative'});
if ~isequal(size(X),[n,r]) || ~isequal(size(B),[n,r]) ...
        || ~isequal(size(Lam0),[r,r]) || any(~isfinite(X(:))) ...
        || any(~isfinite(B(:))) || any(~isfinite(Lam0(:)))
    error('MPGSA:SSNInput','SSN matrices must have compatible finite entries.');
end
info = struct('method','direct','cg_iterations',0,'cg_failures',0, ...
    'stop_reason','iteration_limit','dense_workspace_entries',0, ...
    'iterations',0,'residual',Inf,'converged',false);
if r >= 15, info.method = 'cg'; end
j = 0;
stop_flag = 1;
failureReason = '';
XtX = eye(r);
Xt  = X';
%global  Dn pDn

Lam = Lam0;
X_Lam_prod = B + 2*t*(X*Lam);
[Z,Act_set,Inact_set] = prox_fun(X_Lam_prod,mut,r);
if ~isequal(size(Z),[n,r]) || any(~isfinite(Z(:)))
    r_l = Inf;
    info.stop_reason = 'nonfinite_prox';
    return;
end
ZX = Z'*X;
R_Lam = ZX+ZX'-2*eye(r);
if r < 15
    RE = pDn*R_Lam(:);
end
%  s = s - r_s/gd;
r_l = norm(R_Lam,'fro');
% The CG branch never needs a p^2-by-p^2 dense matrix or duplication map.
if r < 15
    g = zeros(r^2);
    info.dense_workspace_entries = r^4;
end
%g=sparse(n^2,n^2);
lambda = 0.2;
eta1 = 0.1;
eta2 = 0.3;
sigma = r_l;
lambda0 = 1e-3;
while isfinite(r_l) && r_l^2 > inner_tol && j < inner_max_iter
    
    reg = lambda*max(min(r_l,0.1),1e-11);
    nnzZ = nnz(Z);
    if r < 15
        if nnzZ > floor(r*(r+1)/2) % directly compute inverse of G
            for i = 1:r
                g((i*r-r+1:i*r),(i*r-r+1:i*r)) = X'*(Act_set(:,i).*X);
            end
            G = 4*t*(pDn*(g*Dn));
            [LG,UG] = lu(G+ reg*eye(r*(r+1)/2));
            new_d = -(UG\(LG\RE));   % use lu decompostion  solve linear system
            %new_d1 = -(G+ reg*eye(r*(r+1)/2))\RE;
            %LG = chol(G+ reg*eye(r*(r+1)/2),'lower'); %new_d = LG'\(LG\(-RE));
        else% Use SWM Formula  dim: number of non zero of Z
            Xstack = zeros(nnzZ,r^2);
            dim  =0;
            for i = 1:r
                row = find(Act_set(:,i)==1);
                Xstack((dim+1:dim+length(row)) ,(i*r-r+1:i*r)) =  X(row,:);
                dim = length(row) + dim;
            end
            V = Xstack*Dn;   U = 4*t* (pDn*Xstack');
            [LG,UG] = lu(eye(nnzZ) + 1/reg*(V*U));
            new_d = -(1/reg*RE - 1/reg^2 *U*(UG\(LG\(V*RE))));
            % LG = chol(eye(nnzZ) + 1/reg*(V*U),'lower');
            % new_d =  -(1/reg*RE - 1/reg^2 *U*(LG'\(LG\(V*RE))));
            %new_d = -(1/reg*RE - 1/reg^2 *U*((eye(nnzZ) + 1/reg*V*U)\(V*RE)));
        end
        new_d = Dn*new_d;
        %norm_d = norm(new_d)^2;
        new_d = reshape(new_d,r,r);
    else% implement cg
        Blkd = cell(r,1);
        for i=1:r
            % Blkd{i} = X'*(Act_set(:,i).*X);
            ind  =Act_set(:,i);
            if sum(ind) < n/2
                X_ind = X(ind,:);
                Blkd{i} = X_ind'*X_ind;
            else
                ind = Inact_set(:,i);
                % X_ind = X(ind,:);
                X_ind = Xt(:,ind);
                Blkd{i} = XtX -  X_ind*X_ind';
            end
        end
        fun =@(x) linop(Blkd,x,r,t,reg);
        [new_d,cgSteps,cgResidual,cgFlag] = conjgrad(fun,-R_Lam,min(1e-4,1e-3*r_l));
        info.cg_iterations = info.cg_iterations + cgSteps;
        if cgFlag ~= 0
            info.cg_failures = info.cg_failures + 1;
        end
        % A breakdown cannot supply a Newton direction. A finite inexact
        % direction at the CG limit is still tested by the SSN globalization.
        if cgFlag == 2 || ~isfinite(cgResidual)
            failureReason = 'cg_breakdown';
            break;
        end
        % norm_d = norm(new_d)^2;
    end
    if any(~isfinite(new_d(:)))
        failureReason = 'nonfinite_newton_direction';
        break;
    end
    previous_Z = Z;
    dual_slope = sum(sum(R_Lam .* new_d));
    dual_step = 0;
    t_new = 1;
    X_d_prod = 2*t*(X*new_d);
    X_Lam_new_prod = X_Lam_prod + t_new*X_d_prod;
    [Z, Act_set, Inact_set] = prox_fun(X_Lam_new_prod, mut, r);
    ZX = Z'*X;
    R_Lam_new = ZX+ZX'-2*XtX;
    r_l_new = norm(R_Lam_new,'fro');

    while (~isfinite(r_l_new) || r_l_new^2 >= r_l^2*(1 - 0.001*t_new)) && t_new > 1e-3
        if dual_step == 0 && dual_slope < 0
            % Q(Lam) = ||Z(Lam)||_F^2/(2*t) - 2*trace(Lam), with gradient R_Lam.
            dual_change = sum(sum((Z-previous_Z) .* (Z+previous_Z)))/(2*t) ...
                - 2*t_new*trace(new_d);
            if dual_change < 0.001*t_new*dual_slope
                dual_step = t_new;
            end
        end
        t_new = 0.5*t_new;
        X_Lam_new_prod = X_Lam_prod + t_new*X_d_prod;
        [Z, Act_set, Inact_set] = prox_fun(X_Lam_new_prod, mut, r);
        ZX = Z'*X;
        R_Lam_new = ZX+ZX'-2*XtX;
        r_l_new = norm(R_Lam_new,'fro');
    end
    % Retain the residual test as the primary acceptance rule.
    if r_l_new^2 >= r_l^2*(1 - 0.001*t_new) && dual_step > t_new
        t_new = dual_step;
        X_Lam_new_prod = X_Lam_prod + t_new*X_d_prod;
        [Z, Act_set, Inact_set] = prox_fun(X_Lam_new_prod, mut, r);
        ZX = Z'*X;
        R_Lam_new = ZX+ZX'-2*XtX;
        r_l_new = norm(R_Lam_new,'fro');
    end

    if ~isfinite(r_l_new) || any(~isfinite(Z(:)))
        % Keep the last finite proximal point and multiplier on failure.
        Z = previous_Z;
        failureReason = 'nonfinite_trial';
        break;
    end
    Lam = Lam + t_new*new_d;
    r_l = r_l_new;
    %   sigma = r_l;
        R_Lam = R_Lam_new;
        if r < 15
            RE = pDn*R_Lam(:);
        end
        X_Lam_prod = X_Lam_new_prod;
    %     else
    %         V = Lam - sum(sum(R_Lam_new.*(Lam-Lam_new)))/r_l_new^2* R_Lam_new;
    %         X_V_prod = B+2*t*(X*V);
    %         [Z,Act_set,Inact_set] = prox_fun(X_V_prod,mut,r);
    %         ZX = Z'*X;
    %         R_V = ZX+ZX'-2*eye(r);
    %         r_v = norm(R_V,'fro');
    %
    %         if pho>=eta1 && r_v<=r_l  %projection step
    %             Lam = V;
    %             R_Lam = R_V;
    %             RE = pDn*R_Lam(:);
    %             X_Lam_prod = X_V_prod;
    %             r_l = r_v;
    %         else
    %             if pho>=eta1 && r_v > r_l % contraction step
    %                 Lam = Lam - 2*t*R_Lam;
    %                 X_Lam_prod = B + 2*t*(X*Lam);
    %                 [Z,Act_set,Inact_set] = prox_fun(X_Lam_prod,mut,r);
    %                 ZX = Z'*X;
    %                 R_Lam = ZX+ZX'-2*eye(r);
    %                 RE = pDn*R_Lam(:);
    %                 r_l = norm(R_Lam,'fro');
    %             end
    %         end
    %     end
    %
    %     if pho >= eta2
    %         lambda=(lambda0+lambda)/2;
    %     else
    %         if pho> eta1
    %             lambda = min(2*lambda,10^4);
    %
    %         else
    %             lambda = min(lambda*4,10^4);
    %         end
    %     end
    
    j = j+1;
end
stop_flag = double(~(isfinite(r_l) && r_l^2 <= inner_tol ...
    && all(isfinite(Z(:))) && all(isfinite(Lam(:)))));
if stop_flag == 0
    info.stop_reason = 'residual_tolerance';
elseif ~isempty(failureReason)
    info.stop_reason = failureReason;
elseif ~isfinite(r_l)
    info.stop_reason = 'nonfinite_residual';
end
info.iterations = j;
info.residual = r_l;
info.converged = (stop_flag == 0);
end

function V = linop(Block_d,x,n,t,reg)
V = zeros(size(x));

for i = 1:n
    V(:,i) = Block_d{i}*x(:,i);
end
V = 2*t*(V+V') + reg*x;
end
