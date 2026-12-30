% 
% Adapted from the ALMSSN implementation accompanying the work of
% Yuhao Zhou, Chenglong Bao, Chao Ding, and Jun Zhu.
% Upstream source: https://github.com/miskcoo/almssn/blob/8ac940f394b421e29b5d5964a39d01b07892b51d/almssn/SPCANewtonNew.m
% Modified by MPGSA-EMPGSA contributors through 2026-12-30 for the sparse
% trace-ratio problem, including derivative and solver control updates.
% Distributed under the GNU General Public License, version 3.
% See licenses/ALMSN_LICENSE.txt.
classdef ALMSN
properties
    n
    r
    A
    B
    mu
    algname
    manifold
    retraction
    maxcg_iter
    X
    Y
    U
    gX
    gY
    gU
    primal_error
    stationarity_error
    LS

    minGX_ind
    minGX
    rec_c
    rec_X
    rec_Y
    rec_U
    rec_sigma
    rec_cg_regularizer
    rec_gradnorm

    loss
    sparse
    sigma
    iter_num
    residual
    cg_regularizer
    record
    tau
    feps
    maxiter
    maxinner_iter
    maxinner_iter_lim
    maxnewton_iter
    gradnorm
    gradnorm_decay
    gradnorm_min
    sigma_factor
    elapsed_time
    verbose
    num_linesearch
    SSN_number
    SSN_SingleTime
    time
    F_stop
end

methods
%     function ret = mul_AtA(obj, X)
%         ret = X * obj.A' * obj.A;
%     end
% 
%     function ret = AtA_mul(obj, X)
%         ret = obj.A' * (obj.A * X);
%     end

    function ret = trr_grad(obj, X)
        BX = obj.B * X;
        AX = obj.A * X;
        traceXAX = sum(sum(X.*(AX)));
        traceXBX = sum(sum(X.*(BX)));
        ret = 2 * traceXAX * BX / traceXBX^2 - 2 * AX / traceXBX;
    end

    function ret = l1_prox(obj, X, lam)
        ret = sign(X) .* max(0, abs(X) - lam);
    end

    function ret = l1_moreau(obj, X, lam)
        p = (abs(X) < lam);
        ret = p .* (0.5 * X .* X) + (1 - p) .* (lam * abs(X) - 0.5 * lam * lam);
    end

    function ret = objective_smooth(obj, X)
        %ret = -sum(sum(X .* obj.AtA_mul(X)));
        BX = obj.B * X;
        AX = obj.A * X;
        traceXAX = sum(sum(X.*(AX)));
        traceXBX = sum(sum(X.*(BX)));
        ret = -traceXAX / traceXBX;
    end

    function ret = objective(obj, X)
        %ret = obj.objective_smooth(X) + obj.mu * sum(sum(abs(X)));
        ret = obj.objective_smooth(X) +  sum(obj.mu .* sum(abs(X)));
    end

    function G = egrad(obj, X)
        T = X + obj.U / obj.sigma;
        %G = -2 * obj.AtA_mul(X) + obj.sigma * (T - obj.l1_prox(T, obj.mu / obj.sigma));
        G = obj.trr_grad(X) + obj.sigma * (T - obj.l1_prox(T, obj.mu / obj.sigma));   
    end

    function G = rgrad(obj, X)
        G = obj.manifold.proj(X, obj.egrad(X));
    end

    function DzG = ehess(obj, X, Z)
        T = X + obj.U / obj.sigma;
        threshold = obj.mu / obj.sigma;
        E = abs(T) < threshold;
        at_kink = threshold > 0 & abs(T) == threshold;
        if any(at_kink(:))
            % Use one tangent perturbation for all entries on the threshold.
            stream = RandStream('mt19937ar','Seed',0);
            V = obj.manifold.proj(X,randn(stream,size(X)));
            E(at_kink) = T(at_kink).*V(at_kink) < 0;
        end
        BX = obj.B * X;
        AX = obj.A * X;
        traceXAX = sum(sum(X.*(AX)));
        traceXBX = sum(sum(X.*(BX)));
        traceZAX= sum(sum(Z.*(AX)));
        traceZBX= sum(sum(Z.*(BX)));

        DzG_trr = -2 * obj.A * Z / traceXBX + 2 * traceXAX * obj.B * Z / traceXBX^2 + 4 * traceZBX* AX / traceXBX^2 + ...
            (4 * traceZAX/ traceXBX^2 - 8 * traceXAX * traceZBX/ traceXBX^3) * BX;
        DzG = DzG_trr + obj.sigma * Z .* E;

        %DzG = -2 * obj.AtA_mul(Z) + obj.sigma * Z .* E;
    end

    function H = rhess(obj, X, Z)
        H = obj.manifold.ehess2rhess(X, obj.egrad(X), obj.ehess(X, Z), Z);
    end


    function [Z, norm_res, it, status, eig_min] = solve_newton_system_cg(obj, X, G, max_iter, tol, regularizer)
        Z = zeros(size(G));
        R = G;
        P = -R;
        eig_min = inf;
        status = 'iteration_limit';
        applied_steps = 0;
        it = 0;
        for k = 1:max_iter
            norm_rr = sum(R.^2,'all');
            if sqrt(norm_rr) <= tol
                break;
            end
            it = k;
            Hp = obj.rhess(X,P) + regularizer * P;
            norm_pp = sum(P.^2,'all');
            norm_pHp = sum(P.*Hp,'all');
            curvature = norm_pHp/norm_pp;
            if ~isfinite(curvature) || ~isfinite(norm_rr)
                status = 'nonfinite';
                break;
            end
            eig_min = min(eig_min,curvature);
            if curvature <= 0
                status = 'negative_curvature';
                break;
            elseif curvature < 1e-6
                status = 'small_curvature';
                break;
            end
            step = norm_rr/norm_pHp;
            Z = Z + step*P;
            R = R + step*Hp;
            applied_steps = applied_steps+1;
            P = (sum(R.^2,'all')/norm_rr)*P - R;
        end
        if applied_steps == 0
            norm_res = norm(G,'fro');
        else
            norm_res = norm(obj.rhess(X,Z)+regularizer*Z+G,'fro');
        end
        if ~isfinite(norm_res)
            status = 'nonfinite';
        elseif norm_res <= tol && strcmp(status,'iteration_limit')
            status = 'converged';
        end
    end

    function ret = alm_cost(obj, X, sigma, u)
        G = sigma * obj.l1_moreau(X + u / sigma, obj.mu / sigma);
        f = obj.objective_smooth(X);
        ret = f + sum(sum(G));
    end

    function ret = alm_costgrad(obj, X, sigma, u)
        T = X + u / sigma;
        %ret = -2 * obj.AtA_mul(X) + sigma * (T - obj.l1_prox(T, obj.mu / sigma));
        ret = obj.trr_grad(X) + sigma * (T - obj.l1_prox(T, obj.mu / sigma));
    end

    function [F, G] = alm_cost_costgrad(obj, X, sigma, u)
        F = obj.alm_cost(X, sigma, u);
        G = obj.alm_costgrad(X, sigma, u);
    end


    function [obj, status] = subopt_newton(obj, sigma, u)
        obj.SSN_number = obj.SSN_number + 1;
        cost = @(X) obj.alm_cost(X,sigma,u);
        gradient = @(X) obj.manifold.proj(X,obj.alm_costgrad(X,sigma,u));
        cost_and_grad = @(X) obj.alm_cost_costgrad(X,sigma,u);
        X = obj.X;
        gX = gradient(X);
        if norm(gX,'fro') > obj.feps
            X = obj.first_order(X,cost_and_grad,max(obj.gradnorm,obj.feps));
            gX = gradient(X);
        end

        status = 'inner_tolerance';
        used_newton = false;
        search_failed = false;
        search_mode = obj.LS;
        regularizer = obj.cg_regularizer;
        for it = 1:obj.maxnewton_iter
            grad_norm = norm(gX,'fro');
            if grad_norm <= obj.gradnorm || ~isfinite(grad_norm)
                break;
            end

            cg_status = 'iteration_limit';
            for retry = 1:3
                [Z,~,~,cg_status,eig_min] = obj.solve_newton_system_cg( ...
                    X,gX,obj.maxcg_iter,min(1e-5,obj.gradnorm),regularizer);
                switch cg_status
                    case 'negative_curvature'
                        obj.record.cg_negative_curvature = obj.record.cg_negative_curvature+1;
                    case 'small_curvature'
                        obj.record.cg_small_curvature = obj.record.cg_small_curvature+1;
                    case 'iteration_limit'
                        obj.record.cg_iteration_limits = obj.record.cg_iteration_limits+1;
                end
                if ~ismember(cg_status,{'negative_curvature','small_curvature'})
                    break;
                end
                if retry < 3
                    regularizer = max(2*regularizer,1.5*(regularizer-eig_min+1e-5));
                end
            end

            if strcmp(cg_status,'converged')
                if ~used_newton
                    obj.cg_regularizer = max(1e-6,0.8*regularizer);
                end
                regularizer = max(1e-6,0.7*regularizer);
                used_newton = true;
            else
                Z = -gX;
                obj.record.cg_gradient_steps = obj.record.cg_gradient_steps+1;
            end

            slope = sum(gX.*Z,'all');
            norm_z = norm(Z,'fro');
            if search_mode == 1 && -slope < min(1,1e-3*norm_z^0.05)*norm_z^2
                Z = -gX;
                slope = -grad_norm^2;
                obj.record.ls1_gradient_steps = obj.record.ls1_gradient_steps+1;
            end
            [candidate,candidate_gradient,ls_status,reductions] = ...
                obj.line_search(X,gX,Z,slope,cost,gradient,search_mode);
            obj.num_linesearch = obj.num_linesearch+reductions;
            if strcmp(ls_status,'failed')
                obj.record.line_search_failures = obj.record.line_search_failures+1;
                search_failed = true;
                obj.feps = 0.95*obj.feps;
                break;
            end
            X = candidate;
            gX = candidate_gradient;
            if strcmp(ls_status,'ls2_limit')
                obj.record.ls2_limit_acceptances = obj.record.ls2_limit_acceptances+1;
                obj.feps = 0.95*obj.feps;
                % Continue this subproblem with objective decrease after LS-II exhaustion.
                search_mode = 1;
                regularizer = max(regularizer,obj.cg_regularizer);
            end
        end

        if norm(gX,'fro') > obj.gradnorm
            X = obj.first_order(X,cost_and_grad,obj.gradnorm,obj.maxinner_iter_lim);
            gX = gradient(X);
        end
        grad_norm = norm(gX,'fro');
        obj.record.last_subproblem_norm = grad_norm;
        obj.record.last_subproblem_tol = obj.gradnorm;
        if all(isfinite(X(:))) && isfinite(grad_norm) && grad_norm <= obj.gradnorm
            obj.X = X;
            status = 'converged';
        elseif ~isfinite(grad_norm) || any(~isfinite(X(:)))
            status = 'nonfinite_subproblem';
        elseif search_failed
            status = 'line_search_failed';
        end
        obj.record.is_newton(end+1) = used_newton;
    end

    function X = first_order(obj,X,cost_and_grad,gtol,max_steps)
        if nargin < 5
            max_steps = obj.maxinner_iter;
            if obj.iter_num < 5
                max_steps = 3*max_steps;
            end
        end
        options_sd.mxitr = max_steps;
        options_sd.gtol = gtol;
        options_sd.verbosity = obj.verbose;
        options_sd.record = 0;
        options_sd.xtol = 1e-20;
        options_sd.ftol = 1e-20;
        X = OptStiefelGBB(X,cost_and_grad,options_sd);
    end

    function [candidate,candidate_gradient,status,reductions] = line_search(obj,X,gX,Z,slope,cost,gradient,search_mode)
        candidate = X;
        candidate_gradient = gX;
        status = 'failed';
        max_reductions = floor(log2(1/1e-4));
        if search_mode == 1
            current_cost = cost(X);
        else
            current_norm = norm(gX,'fro');
        end
        for reductions = 0:max_reductions
            alpha = 0.5^reductions;
            trial = obj.retraction(X,alpha*Z);
            if any(~isfinite(trial(:)))
                continue;
            end
            trial_gradient = gradient(trial);
            if any(~isfinite(trial_gradient(:)))
                continue;
            end
            if search_mode == 1
                trial_cost = cost(trial);
                if isfinite(trial_cost) && trial_cost <= current_cost + 0.1*alpha*slope
                    candidate = trial;
                    candidate_gradient = trial_gradient;
                    status = 'accepted';
                    return;
                end
            else
                candidate = trial;
                candidate_gradient = trial_gradient;
                if norm(trial_gradient,'fro') <= (1-0.2*alpha)*current_norm
                    status = 'accepted';
                    return;
                end
                status = 'ls2_limit';
            end
        end
    end


    function obj = update(obj)
        obj.gradnorm = max(obj.gradnorm_min,obj.gradnorm_decay^obj.iter_num);
        if obj.iter_num > 2
            obj.gradnorm = max(obj.gradnorm_min,min(obj.gradnorm,5*norm(obj.gU,'fro')));
        end
        t0 = tic;
        [obj,inner_status] = obj.subopt_newton(obj.sigma,obj.U);
        obj.SSN_SingleTime(end+1) = toc(t0);
        if ~strcmp(inner_status,'converged')
            obj.record.stop_reason = inner_status;
            return;
        end
        obj.Y = obj.l1_prox(obj.X + obj.U/obj.sigma,obj.mu/obj.sigma);
        obj.U = obj.U + obj.sigma*(obj.X-obj.Y);
        obj = obj.KKT();
        residual = max(abs(obj.gU),[],'all');
        L = log10(norm(obj.gU,'fro'))-log10(norm(obj.gX,'fro'));
        if (residual >= obj.tau*obj.residual && L > -1.4) || L > 0.4
            obj.sigma = max(obj.sigma*obj.sigma_factor,norm(obj.U,'fro')^1.02);
        end

        obj.iter_num = obj.iter_num+1;
        gx_error = max(abs(obj.gX),[],'all');
        if gx_error < obj.minGX
            obj.minGX_ind = obj.iter_num;
            obj.minGX = gx_error;
            obj.rec_X = obj.X;
            obj.rec_Y = obj.Y;
            obj.rec_U = obj.U;
            obj.rec_sigma = obj.sigma;
            obj.rec_cg_regularizer = obj.cg_regularizer;
            obj.rec_gradnorm = obj.gradnorm;
        end

        if obj.iter_num > 5
            if gx_error > 50*obj.minGX || obj.iter_num-obj.minGX_ind > 15 || L < -2
                obj.rec_c = obj.rec_c+1;
            end
            if obj.rec_c > 8 && obj.maxinner_iter < obj.maxinner_iter_lim
                obj.rec_c = 0;
                obj.maxinner_iter = min(obj.maxinner_iter_lim,ceil(1.4*obj.maxinner_iter));
                obj.X = obj.rec_X;
                obj.Y = obj.rec_Y;
                obj.U = obj.rec_U;
                obj.sigma = 0.7*obj.rec_sigma;
                obj.cg_regularizer = obj.rec_cg_regularizer;
                obj.gradnorm = obj.rec_gradnorm;
                obj = obj.KKT();
                obj.record.rollbacks = obj.record.rollbacks+1;
            end
        end
        obj.residual = max(abs(obj.gU),[],'all');
        obj = obj.record_iteration();
    end


    function obj = KKT(obj)
        x_scale = 1+norm(obj.X,'fro');
        y_scale = 1+norm(obj.Y,'fro');
        obj.gX = obj.manifold.proj(obj.X,obj.trr_grad(obj.X)+obj.U)/x_scale;
        zero_Y = obj.Y == 0;
        obj.gY = (obj.mu*sign(obj.Y)-obj.U);
        obj.gY(zero_Y) = -obj.l1_prox(obj.U(zero_Y),obj.mu);
        obj.gY = obj.gY/y_scale;
        obj.gU = obj.X-obj.Y;
        obj.primal_error = max(abs(obj.gU),[],'all')/max(x_scale,y_scale);
        obj.stationarity_error = max(abs(obj.gX),[],'all')+max(abs(obj.gY),[],'all');
        obj.sparse = nnz(abs(obj.X) <= 1e-5)/(obj.n*obj.r);
        obj.loss = obj.objective(obj.X);
    end

    function obj = record_iteration(obj)
        obj.record.gX(end+1) = max(abs(obj.gX),[],'all');
        obj.record.gY(end+1) = max(abs(obj.gY),[],'all');
        obj.record.gU(end+1) = max(abs(obj.gU),[],'all');
        obj.record.primal_error(end+1) = obj.primal_error;
        obj.record.stationarity_error(end+1) = obj.stationarity_error;
        obj.record.gradnorm(end+1) = obj.gradnorm;
        obj.record.sigma(end+1) = obj.sigma;
        obj.record.sparse(end+1) = obj.sparse;
        obj.record.loss(end+1) = obj.loss;
    end

    function obj = run(obj, tol)
        tstart = tic;
        i = 0;
        for i = 1:obj.maxiter
            obj = obj.update();
            if ~strcmp(obj.record.stop_reason,'maxiter')
                break;
            end
            if obj.primal_error <= tol && obj.stationarity_error <= tol
                obj.record.stop_reason = 'converged';
                break;
            end
        end
        if isempty(obj.record.loss)
            obj = obj.KKT();
            obj = obj.record_iteration();
        end
        obj.time(end+1) = toc(tstart);
        obj.record.time = obj.time;
        obj.record.iteration = i;
        obj.record.SSN_number = obj.SSN_number;
        obj.record.num_linesearch = obj.num_linesearch;
        obj.record.SSN_SingleTime = obj.SSN_SingleTime;
        obj.record.converged = strcmp(obj.record.stop_reason,'converged');
        print_format = '%s:                %5.3f         %5.6e          %5.4f        %5.6f          %5d            %5d\n';
        fprintf(1,print_format,obj.algname,i,obj.record.loss(end),obj.time(end), ...
            obj.record.sparse(end),obj.num_linesearch,obj.SSN_number);
    end

    function obj = init_rand(obj,options)
        obj.A = options.A;
        obj.B = options.B;
        obj.mu = options.mu;
        obj.n = options.n;
        obj.r = options.p;
        obj.tau = options.tau;
        obj.sigma = 1;
        obj.maxinner_iter = options.maxinner_iter;
        obj.gradnorm = options.gradnorm_decay;
        obj.maxiter = options.maxiter;
        obj.maxinner_iter_lim = options.maxinner_iter * 4;
        obj.maxnewton_iter = options.maxnewton_iter;
        obj.gradnorm_decay = options.gradnorm_decay;
        obj.gradnorm_min = options.gradnorm_min;
        obj.sigma_factor = options.sigma_factor;
        obj.manifold = stiefelfactory(obj.n, obj.r);
        obj.feps = 8.0e-4;
        obj.verbose = options.verbose;
        obj.minGX = inf;
        obj.rec_c = 0;
        obj.LS = options.LS;

        %obj.X = obj.manifold.rand();
        obj.X = options.x_init;
        obj.Y = zeros([obj.n obj.r]);
        obj.U = zeros([obj.n obj.r]);
        obj.iter_num = 1;
        obj.residual = 1.0e10;
        obj.cg_regularizer = 3;
        obj.num_linesearch = 0;
        obj.SSN_number = 0;
        obj.SSN_SingleTime = [];
        obj.time=[];
        obj.F_stop = options.F_stop;

        if isfield(options, 'retraction')
            if options.retraction == "exp"
                obj.retraction = obj.manifold.exp;
            elseif options.retraction == "retr"
                obj.retraction = obj.manifold.retr;
            elseif options.retraction == "polar"
                obj.retraction = obj.manifold.retr_polar;
            else
                obj.retraction = obj.manifold.retr;
            end
        else
            obj.retraction = obj.manifold.retr;
        end

        if isfield(options, 'maxcg_iter')
            obj.maxcg_iter = options.maxcg_iter;
        else
            obj.maxcg_iter = 300;
        end

        if isfield(options, 'algname')
            obj.algname = options.algname;
        else
            obj.algname = 'ALMSN';
        end


        obj.record.gX = [];
        obj.record.gY = [];
        obj.record.gU = [];
        obj.record.primal_error = [];
        obj.record.stationarity_error = [];
        obj.record.stop_reason = 'maxiter';
        obj.record.converged = false;
        obj.record.cg_negative_curvature = 0;
        obj.record.cg_small_curvature = 0;
        obj.record.cg_iteration_limits = 0;
        obj.record.cg_gradient_steps = 0;
        obj.record.ls1_gradient_steps = 0;
        obj.record.ls2_limit_acceptances = 0;
        obj.record.line_search_failures = 0;
        obj.record.rollbacks = 0;
        obj.record.last_subproblem_norm = inf;
        obj.record.last_subproblem_tol = inf;
        obj.record.gradnorm = [];
        obj.record.sigma = [];
        obj.record.sparse = [];
        obj.record.loss = [];
        obj.record.time = [];
        obj.record.is_newton = [];
        obj.record.SSN_number = [];
        obj.record.num_linesearch = [];
        obj.record.SSN_SingleTime = [];
            
    end

    function obj = init(obj,options)
        obj = obj.init_rand(options);
        obj.U = zeros([obj.n obj.r]);
        obj.X = options.x_init;
        obj.Y = obj.l1_prox(obj.X + obj.U / obj.sigma, obj.mu / obj.sigma);
    end

end
end
