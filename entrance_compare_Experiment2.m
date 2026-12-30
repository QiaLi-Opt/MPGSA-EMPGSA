clc; clear; close all;

% add the path 
addpath ./misc
addpath ./SSN_subproblem
addpath ./matrix_produce
addpath ./algo_IO/dc_KyFan/
addpath ./algorithm
addpath ./algorithm/dc_KyFan/
warning('off')

% dimension for the matrix
n_set = [100;200;300;400;500;600;700;800;900;1000;1200;1500;2000;3000;4000;5000]; 
p_set = [1;2;3;4;5;6;7;8;9;10];

% sparse parameter
%mu_set = [0.005,0.007,0.07,0.5,2];
mu_set = [0.4,0.5,0.6,0.7,0.8,0.9,1,1.2,1.5,2];

% experiment parameter
% average number
%N = 20;
%N=10;
dcKfan=0;
dcKfan_max=0;
test_mu = 1.2;
K = 3;
eta = 1e-8;
for id_n = 1:1
    % select n for this test
    n = n_set(id_n);
    
    for id_p = 1:1 
        % select p for this test
        p = p_set(id_p);

        % success counting
        succ_no.MPGSA_dcKFan = 0;
        succ_no.MPGSA_dcKFan_ada = 0;
        succ_no.MPGSA_dcKFan_Tsearch = 0;
        succ_no.MPGSA_dcKFan_max = 0;
        succ_no.MPGSA_dcKFan_max_ada = 0;
        succ_no.MPGSA_dcKFan_max_Tsearch = 0;

        % Keep the raw metrics and a separate eligibility mask for averages.
        MPGSA_dcKFan.success = false(1,50);
        MPGSA_dcKFan_max.success = false(1,50);

        % algorithm run N times and then get the average as result
        for test_id = 1:50
            %rng(test_id);
            rng(test_id*10);
            % print parameter   
            fid=1;
            fprintf(fid,'-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------\n');
            fprintf(fid,'- n -- p -- mu --------\n');
            fprintf(fid,'%4d %3d    %3.3f \n',n,p,test_mu);
            fprintf(fid,'-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------\n');
            fprintf(fid,' Alg      *****************     Iter ************  Fval ********** Cputime ****** Sparsity *********** LineSearch ********** ||V||_F ******* SSN_num *** SSN_inexact_num *** lines_inexact_num\n');

            %% produce the problem's matrix
            problem_type = 2;
           
            %rng(test_id + 1);

                para.n = n; para.p = p;
                para.K = K;
                produce_problem = problem_dc_max(para,test_mu);
            % MPGSA_dcKFan
        
            MPGSA_dcKFan_option = set_option(produce_problem,'MPGSA_dcKFan');
            MPGSA_dcKFan_option.K = K;
            [MPGSA_dcKFan_output,flag_succ.MPGSA_dcKFan] = algo_MPGSA_dcKFan(MPGSA_dcKFan_option);
            MPGSA_dcKFan.F(test_id) = MPGSA_dcKFan_output.fval;   MPGSA_dcKFan.iter(test_id) = MPGSA_dcKFan_output.iter;
            MPGSA_dcKFan.times(test_id) = MPGSA_dcKFan_output.time;   MPGSA_dcKFan.sparse(test_id) = MPGSA_dcKFan_output.spar;    
            MPGSA_dcKFan.num_linesearch(test_id) = MPGSA_dcKFan_output.num_linesearch;
            MPGSA_dcKFan.Vf_stop(test_id) = MPGSA_dcKFan_output.Vf_stop;
            MPGSA_dcKFan.SSN_num(test_id) = MPGSA_dcKFan_output.SSN_num;
            MPGSA_dcKFan.SSN_fail(test_id) = MPGSA_dcKFan_output.SSN_fail;
            MPGSA_dcKFan.line_fail(test_id) = MPGSA_dcKFan_output.line_fail;
            MPGSA_dcKFan.flag(test_id) = flag_succ.MPGSA_dcKFan;
            [MPGSA_dcKFan.success(test_id), MPGSA_dcKFan.stop_reason{test_id}] = ...
                experiment_solver_status(MPGSA_dcKFan_output, flag_succ.MPGSA_dcKFan, [n,p]);
            if MPGSA_dcKFan.success(test_id)
                succ_no.MPGSA_dcKFan = succ_no.MPGSA_dcKFan + 1;
            else
                fprintf(fid, 'MPGSA_dcKFan trial %d excluded: %s.\n', ...
                    test_id, MPGSA_dcKFan.stop_reason{test_id});
            end


            % MPGSA_dcKFan_max
            MPGSA_dcKFan_max_option = set_option(produce_problem,'MPGSA_dcKFan_max');
            MPGSA_dcKFan_max_option.K = K;
            MPGSA_dcKFan_max_option.eta = eta;
            [MPGSA_dcKFan_max_output,flag_succ.MPGSA_dcKFan_max] = algo_MPGSA_dcKFan_max(MPGSA_dcKFan_max_option);
            MPGSA_dcKFan_max.F(test_id) = MPGSA_dcKFan_max_output.fval;   MPGSA_dcKFan_max.iter(test_id) = MPGSA_dcKFan_max_output.iter;
            MPGSA_dcKFan_max.times(test_id) = MPGSA_dcKFan_max_output.time;   MPGSA_dcKFan_max.sparse(test_id) = MPGSA_dcKFan_max_output.spar;    
            MPGSA_dcKFan_max.num_linesearch(test_id) = MPGSA_dcKFan_max_output.num_linesearch;
            MPGSA_dcKFan_max.Vf_stop(test_id) = MPGSA_dcKFan_max_output.Vf_stop;
            MPGSA_dcKFan_max.SSN_num(test_id) = MPGSA_dcKFan_max_output.SSN_num;
            MPGSA_dcKFan_max.SSN_fail(test_id) = MPGSA_dcKFan_max_output.SSN_fail;
            MPGSA_dcKFan_max.line_fail(test_id) = MPGSA_dcKFan_max_output.line_fail;
            MPGSA_dcKFan_max.flag(test_id) = flag_succ.MPGSA_dcKFan_max;
            [MPGSA_dcKFan_max.success(test_id), MPGSA_dcKFan_max.stop_reason{test_id}] = ...
                experiment_solver_status(MPGSA_dcKFan_max_output, flag_succ.MPGSA_dcKFan_max, [n,p]);
            if MPGSA_dcKFan_max.success(test_id)
                succ_no.MPGSA_dcKFan_max = succ_no.MPGSA_dcKFan_max + 1;
            else
                fprintf(fid, 'MPGSA_dcKFan_max trial %d excluded: %s.\n', ...
                    test_id, MPGSA_dcKFan_max.stop_reason{test_id});
            end


            dcKfan=dcKfan+(MPGSA_dcKFan.success(test_id) && abs(produce_problem.OptVal-MPGSA_dcKFan_output.fval)<=1e-6);
            dcKfan_max=dcKfan_max+(MPGSA_dcKFan_max.success(test_id) && abs(produce_problem.OptVal-MPGSA_dcKFan_max_output.fval)<=1e-6);
        end
    end

    %% record the average result
    % iter
    iter.MPGSA_dcKFan(id_n) =  experiment_success_mean(MPGSA_dcKFan.iter, MPGSA_dcKFan.success);
    iter.MPGSA_dcKFan_max(id_n) =  experiment_success_mean(MPGSA_dcKFan_max.iter, MPGSA_dcKFan_max.success);


    % Fval
    Fval.MPGSA_dcKFan(id_n) =  experiment_success_mean(MPGSA_dcKFan.F, MPGSA_dcKFan.success);
    Fval.MPGSA_dcKFan_max(id_n) =  experiment_success_mean(MPGSA_dcKFan_max.F, MPGSA_dcKFan_max.success);


    % time
    time.MPGSA_dcKFan(id_n) =  experiment_success_mean(MPGSA_dcKFan.times, MPGSA_dcKFan.success);
    time.MPGSA_dcKFan_max(id_n) =  experiment_success_mean(MPGSA_dcKFan_max.times, MPGSA_dcKFan_max.success);


    % sparsity
    sparsity.MPGSA_dcKFan(id_n) =  experiment_success_mean(MPGSA_dcKFan.sparse, MPGSA_dcKFan.success);
    sparsity.MPGSA_dcKFan_max(id_n) =  experiment_success_mean(MPGSA_dcKFan_max.sparse, MPGSA_dcKFan_max.success);


    % num_linesearch
    num_linesearch.MPGSA_dcKFan(id_n) =  experiment_success_mean(MPGSA_dcKFan.num_linesearch, MPGSA_dcKFan.success);
    num_linesearch.MPGSA_dcKFan_max(id_n) =  experiment_success_mean(MPGSA_dcKFan_max.num_linesearch, MPGSA_dcKFan_max.success);


    % Vf_stop
    Vf_stop.MPGSA_dcKFan(id_n) =  experiment_success_mean(MPGSA_dcKFan.Vf_stop, MPGSA_dcKFan.success);
    Vf_stop.MPGSA_dcKFan_max(id_n) =  experiment_success_mean(MPGSA_dcKFan_max.Vf_stop, MPGSA_dcKFan_max.success);


    % SSN_num
    SSN_num.MPGSA_dcKFan(id_n) =  experiment_success_mean(MPGSA_dcKFan.SSN_num, MPGSA_dcKFan.success);
    SSN_num.MPGSA_dcKFan_max(id_n) =  experiment_success_mean(MPGSA_dcKFan_max.SSN_num, MPGSA_dcKFan_max.success);

    % SSN_fail
    SSN_fail.MPGSA_dcKFan(id_n) =  experiment_success_mean(MPGSA_dcKFan.SSN_fail, MPGSA_dcKFan.success);
    SSN_fail.MPGSA_dcKFan_max(id_n) =  experiment_success_mean(MPGSA_dcKFan_max.SSN_fail, MPGSA_dcKFan_max.success);


    % line_fail
    line_fail.MPGSA_dcKFan(id_n) =  experiment_success_mean(MPGSA_dcKFan.line_fail, MPGSA_dcKFan.success);
    line_fail.MPGSA_dcKFan_max(id_n) =  experiment_success_mean(MPGSA_dcKFan_max.line_fail, MPGSA_dcKFan_max.success);


    %% print out the average result
    fprintf(fid, 'Means include successful runs only; no successful runs gives NaN.\n');
    fprintf(fid, 'MPGSA_dcKFan convergence successes: %d/%d; failures: %d.\n', ...
        succ_no.MPGSA_dcKFan, numel(MPGSA_dcKFan.success), sum(~MPGSA_dcKFan.success));
    fprintf(fid, 'MPGSA_dcKFan_max convergence successes: %d/%d; failures: %d.\n', ...
        succ_no.MPGSA_dcKFan_max, numel(MPGSA_dcKFan_max.success), sum(~MPGSA_dcKFan_max.success));
    fprintf(fid,'===============================================================================================================================================================================================\n');
    fprintf(fid,'- n -- p -- mu --------\n');
    fprintf(fid,'%4d %3d    %3.3f \n',n,p,test_mu);
    fprintf(fid,'-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------\n');
    fprintf(fid,' Alg      *****************     Iter ************  Fval ********** Cputime ****** Sparsity *********** LineSearch ********** ||V||_F ******* SSN_num *** SSN_inexact_num *** lines_inexact_num\n');
    print_format = 'MPGSA_dcKFan:                %1.3f          %1.6e          %1.4f         %3.6f            %1.3f                  %1.2e        %1.3f                 %d               %d\n';
    fprintf(fid,print_format, iter.MPGSA_dcKFan(id_n), Fval.MPGSA_dcKFan(id_n), time.MPGSA_dcKFan(id_n),sparsity.MPGSA_dcKFan(id_n),num_linesearch.MPGSA_dcKFan(id_n),Vf_stop.MPGSA_dcKFan(id_n),SSN_num.MPGSA_dcKFan(id_n),SSN_fail.MPGSA_dcKFan(id_n),line_fail.MPGSA_dcKFan(id_n));
    print_format = 'MPGSA_dcKFan_max:            %1.3f          %1.6e          %1.4f         %3.6f            %1.3f                  %1.2e        %1.3f                 %d               %d\n';
    fprintf(fid,print_format, iter.MPGSA_dcKFan_max(id_n), Fval.MPGSA_dcKFan_max(id_n), time.MPGSA_dcKFan_max(id_n),sparsity.MPGSA_dcKFan_max(id_n),num_linesearch.MPGSA_dcKFan_max(id_n),Vf_stop.MPGSA_dcKFan_max(id_n),SSN_num.MPGSA_dcKFan_max(id_n),SSN_fail.MPGSA_dcKFan_max(id_n),line_fail.MPGSA_dcKFan_max(id_n));
    dcKfan
    dcKfan_max
end